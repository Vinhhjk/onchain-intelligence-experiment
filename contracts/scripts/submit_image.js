/**
 * Submit any JPG/PNG image + 0.01 MON to MonadCatClassifier in 1 transaction:
 *   - If CAT:     swaps 0.01 MON -> USDC on the Uniswap V2 pool and sends USDC to your wallet
 *   - If NOT CAT: permanently burns the 0.01 MON to 0x...dEaD
 *
 * Usage (from `contracts/`):
 *   $env:IMAGE_PATH="../cat_model/test_cat_img_1.jpg"; npx hardhat run scripts/submit_image.js --network monadTestnet
 */
const hre = require("hardhat");
const path = require("path");
const { execFileSync } = require("child_process");
const { getNetworkConfig } = require("./config_io");

async function main() {
  const imagePath = process.env.IMAGE_PATH;
  if (!imagePath) {
    throw new Error("Set IMAGE_PATH env var, e.g. $env:IMAGE_PATH='../cat_model/test_cat_img_1.jpg'");
  }
  const resolvedImg = path.resolve(imagePath);

  const netCfg = getNetworkConfig(hre.network.name);
  const classifierAddr = process.env.CLASSIFIER_ADDRESS || netCfg.classifier;
  const usdcAddr = netCfg.usdc;
  if (!classifierAddr) {
    throw new Error(`No classifier address found for ${hre.network.name} in cat_config.json. Deploy first!`);
  }

  // Preprocess the photo with the exact same smart crop + 32x32 resize as Python
  const catModelDir = path.resolve(__dirname, "../../cat_model");
  const pyCode = `
import sys
from pathlib import Path
sys.path.insert(0, r"${catModelDir}")
from test_cat_image import preprocess_image
chw = preprocess_image(Path(r"${resolvedImg}"), crop_mode="smart")
print("0x" + chw.tobytes().hex())
`;
  const imgHex = execFileSync("python", ["-c", pyCode], { encoding: "utf-8" }).trim();
  console.log(`Preprocessed ${resolvedImg} -> 3,072 bytes CHW RGB`);

  const [signer] = await hre.ethers.getSigners();
  const classifier = await hre.ethers.getContractAt("MonadCatClassifier", classifierAddr);
  const fee = await classifier.SUBMISSION_FEE();

  // 1. Free preview via eth_call
  const [previewScore, previewIsCat] = await classifier.classify(imgHex);
  const quote = await classifier.quoteUsdcOut();
  console.log(
    `Preview (eth_call): ${
      previewIsCat
        ? `CAT -> Action A (swap 0.01 MON -> ~${hre.ethers.formatUnits(quote, 6)} USDC)`
        : "NOT CAT -> Action B (burn 0.01 MON)"
    } | score=${previewScore}`
  );

  // 2. Estimate tight gasLimit for Monad's gasLimit-based fee model (+5% buffer, max 30M)
  const estGas = await classifier.submitImage.estimateGas(imgHex, { value: fee });
  const tightGasLimit = (estGas * 105n) / 100n;
  const finalGasLimit = tightGasLimit > 30_000_000n ? 30_000_000n : tightGasLimit;
  console.log(
    `Submitting 1-tx inference + 0.01 MON (estimated=${estGas.toLocaleString()}, gasLimit=${finalGasLimit.toLocaleString()})...`
  );

  const usdcBefore = usdcAddr
    ? await (await hre.ethers.getContractAt("TestUSDC", usdcAddr)).balanceOf(signer.address)
    : 0n;

  const tx = await classifier.submitImage(imgHex, { value: fee, gasLimit: finalGasLimit });
  console.log(`Tx hash: ${tx.hash}`);
  const receipt = await tx.wait();
  console.log(`Confirmed in block ${receipt.blockNumber} | gasUsed=${receipt.gasUsed.toLocaleString()}`);

  if (usdcAddr) {
    const usdcAfter = await (await hre.ethers.getContractAt("TestUSDC", usdcAddr)).balanceOf(signer.address);
    const diff = usdcAfter - usdcBefore;
    if (diff > 0n) {
      console.log(`Action A Result: Received +${hre.ethers.formatUnits(diff, 6)} USDC!`);
    } else {
      console.log("Action B Result: 0.01 MON burned to 0x000000000000000000000000000000000000dEaD.");
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
