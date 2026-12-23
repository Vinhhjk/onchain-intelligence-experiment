const { expect } = require("chai");
const { ethers } = require("hardhat");
const fs = require("fs");
const path = require("path");
const { execFileSync } = require("child_process");

const CAT_MODEL_DIR = path.resolve(__dirname, "../../cat_model");
const BIN_PATH = path.join(CAT_MODEL_DIR, "monad_cat_cnn.bin");
const BURN_ADDRESS = "0x000000000000000000000000000000000000dEaD";
const SUBMISSION_FEE = ethers.parseEther("0.01");

function getPythonVector(imageFileName) {
  const imgPath = path.join(CAT_MODEL_DIR, imageFileName);
  const pyCode = `
import json, sys
from pathlib import Path
sys.path.insert(0, r"${CAT_MODEL_DIR}")
from test_cat_image import load_monad_bin, preprocess_image, infer_int_solidity, BIN_PATH, META_PATH
conv_layers, fc_layer, meta, _ = load_monad_bin(BIN_PATH, META_PATH)
chw = preprocess_image(Path(r"${imgPath}"), crop_mode="smart")
score = int(infer_int_solidity(chw, conv_layers, fc_layer)[0])
print(json.dumps({"hex": "0x" + chw.tobytes().hex(), "score": score}))
`;
  const out = execFileSync("python", ["-c", pyCode], { encoding: "utf-8" }).trim();
  return JSON.parse(out);
}

describe("MonadCatClassifier + Native MON/USDC Uniswap V2 Pool", function () {
  this.timeout(120000);

  let deployer;
  let user;
  let usdc;
  let factory;
  let pair;
  let weightsPtr;
  let classifier;

  before(async function () {
    [deployer, user] = await ethers.getSigners();

    // 1. Deploy TestUSDC (1,000,000 USDC, 6 decimals)
    const TestUSDC = await ethers.getContractFactory("TestUSDC");
    usdc = await TestUSDC.deploy(ethers.parseUnits("1000000", 6));
    await usdc.waitForDeployment();

    // 2. Deploy Native-MON Uniswap V2 Factory + MON/USDC Pair & seed 50 native MON + 10,000 USDC
    const Factory = await ethers.getContractFactory("UniswapV2Factory");
    factory = await Factory.deploy(deployer.address);
    await factory.waitForDeployment();

    await (await factory.createPair(ethers.ZeroAddress, await usdc.getAddress())).wait();
    const pairAddr = await factory.getPair(ethers.ZeroAddress, await usdc.getAddress());
    pair = await ethers.getContractAt("UniswapV2Pair", pairAddr);

    const seedMon = ethers.parseEther("50");
    const seedUsdc = ethers.parseUnits("10000", 6);
    await (await usdc.transfer(pairAddr, seedUsdc)).wait();
    await (await pair.mint(deployer.address, { value: seedMon })).wait();

    // 3. Deploy SSTORE2 weights (`monad_cat_cnn.bin`)
    const weightsBuf = fs.readFileSync(BIN_PATH);
    expect(weightsBuf.length).to.equal(15316);
    const weightsHex = "0x" + weightsBuf.toString("hex");

    const WeightsDeployer = await ethers.getContractFactory("WeightsDeployer");
    const wd = await WeightsDeployer.deploy();
    await wd.waitForDeployment();
    const wdTx = await wd.deploy(weightsHex);
    const wdReceipt = await wdTx.wait();
    const ev = wdReceipt.logs
      .map((l) => {
        try {
          return wd.interface.parseLog(l);
        } catch {
          return null;
        }
      })
      .find((e) => e && e.name === "WeightsDeployed");
    weightsPtr = ev.args.pointer;

    // 4. Deploy MonadCatClassifier wired to SSTORE2 + Native MON/USDC pair
    const Classifier = await ethers.getContractFactory("MonadCatClassifier");
    classifier = await Classifier.deploy(
      weightsPtr,
      await usdc.getAddress(),
      pairAddr,
      0
    );
    await classifier.waitForDeployment();
  });

  it("seeds the Native MON/USDC Uniswap V2 pool with exact 50 native MON and 10,000 USDC", async function () {
    expect(await pair.token0()).to.equal(ethers.ZeroAddress);
    expect(await pair.token1()).to.equal(await usdc.getAddress());

    const [reserveMon, reserveUsdc] = await pair.getReserves();
    expect(reserveMon).to.equal(ethers.parseEther("50"));
    expect(reserveUsdc).to.equal(ethers.parseUnits("10000", 6));
    expect(await ethers.provider.getBalance(await pair.getAddress())).to.equal(ethers.parseEther("50"));

    // 0.01 MON into 50 MON / 10,000 USDC pool with 0.3% Uniswap V2 fee => 1.993602 USDC
    const quote = await classifier.quoteUsdcOut();
    expect(quote).to.equal(1_993_602n);
  });

  it("Action A (CAT): swaps 0.01 native MON -> USDC in 1 tx (< 30M gas) and matches Python bit-for-bit", async function () {
    const vec = getPythonVector("test_cat_img_1.jpg");
    const expectedUsdc = await classifier.quoteUsdcOut();
    const usdcBefore = await usdc.balanceOf(user.address);

    const tx = await classifier.connect(user).submitImage(vec.hex, {
      value: SUBMISSION_FEE,
      gasLimit: 30_000_000,
    });
    const receipt = await tx.wait();

    const usdcAfter = await usdc.balanceOf(user.address);
    const receivedUsdc = usdcAfter - usdcBefore;
    console.log(
      `    CAT (test_cat_img_1.jpg): score=${vec.score}, swapped 0.01 MON -> ${ethers.formatUnits(receivedUsdc, 6)} USDC | gasUsed=${receipt.gasUsed.toLocaleString()} / 30,000,000`
    );

    expect(receivedUsdc).to.equal(expectedUsdc);
    expect(receipt.gasUsed).to.be.lessThan(30_000_000n);
    expect(await classifier.catCount()).to.equal(1n);
    expect(await classifier.totalMonSwapped()).to.equal(SUBMISSION_FEE);
    expect(await classifier.totalUsdcOut()).to.equal(expectedUsdc);

    await expect(tx)
      .to.emit(classifier, "ActionASwappedForUSDC")
      .withArgs(user.address, ethers.keccak256(vec.hex), BigInt(vec.score), SUBMISSION_FEE, expectedUsdc, 1n);

    // Verify pool native MON balance & reserve increased to 50.01 MON
    const [reserveMon] = await pair.getReserves();
    expect(reserveMon).to.equal(ethers.parseEther("50.01"));
    expect(await ethers.provider.getBalance(await pair.getAddress())).to.equal(ethers.parseEther("50.01"));
  });

  it("Action B (NOT CAT): burns 0.01 native MON to 0x...dEaD in 1 tx (< 30M gas) and matches Python bit-for-bit", async function () {
    const vec = getPythonVector("dog_img_1.jpg");
    const burnBefore = await ethers.provider.getBalance(BURN_ADDRESS);
    const usdcBefore = await usdc.balanceOf(user.address);

    const tx = await classifier.connect(user).submitImage(vec.hex, {
      value: SUBMISSION_FEE,
      gasLimit: 30_000_000,
    });
    const receipt = await tx.wait();

    const burnAfter = await ethers.provider.getBalance(BURN_ADDRESS);
    const usdcAfter = await usdc.balanceOf(user.address);
    console.log(
      `    NOT CAT (dog_img_1.jpg):  score=${vec.score}, burned ${ethers.formatEther(burnAfter - burnBefore)} MON to 0x...dEaD | gasUsed=${receipt.gasUsed.toLocaleString()} / 30,000,000`
    );

    expect(burnAfter - burnBefore).to.equal(SUBMISSION_FEE);
    expect(usdcAfter).to.equal(usdcBefore);
    expect(receipt.gasUsed).to.be.lessThan(30_000_000n);
    expect(await classifier.notCatCount()).to.equal(1n);
    expect(await classifier.totalMonBurned()).to.equal(SUBMISSION_FEE);

    await expect(tx)
      .to.emit(classifier, "ActionBBurnedMON")
      .withArgs(user.address, ethers.keccak256(vec.hex), BigInt(vec.score), SUBMISSION_FEE, 1n);
  });

  it("enforces exact 0.01 MON fee, 3,072-byte input, and owner-only threshold", async function () {
    const vec = getPythonVector("test_cat_img_1.jpg");

    await expect(
      classifier.connect(user).submitImage(vec.hex, { value: 0 })
    ).to.be.revertedWithCustomError(classifier, "InvalidSubmissionFee");

    await expect(
      classifier.connect(user).submitImage(vec.hex, { value: ethers.parseEther("0.02") })
    ).to.be.revertedWithCustomError(classifier, "InvalidSubmissionFee");

    await expect(
      classifier.connect(user).submitImage("0x1234", { value: SUBMISSION_FEE })
    ).to.be.revertedWithCustomError(classifier, "InvalidInputLength");

    await expect(
      classifier.connect(user).setThreshold(200_000)
    ).to.be.revertedWithCustomError(classifier, "Unauthorized");
  });
});
