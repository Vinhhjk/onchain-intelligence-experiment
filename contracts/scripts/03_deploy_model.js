const hre = require("hardhat");
const fs = require("fs");
const path = require("path");
const { getNetworkConfig, updateCatConfig } = require("./config_io");

async function deployModel(overrideAddrs = {}) {
  const network = await hre.ethers.provider.getNetwork();
  const existing = getNetworkConfig(hre.network.name);

  const usdcAddr = overrideAddrs.usdc || existing.usdc;
  const pairAddr = overrideAddrs.pair || existing.pair;
  if (!usdcAddr || !pairAddr) {
    throw new Error("Missing usdc/pair in cat_config.json. Run 01_deploy_tokens.js and 02_deploy_dex.js first.");
  }

  console.log(`\n[3/3] Deploying SSTORE2 Weights & MonadCatClassifier on ${hre.network.name} (chainId=${network.chainId})`);

  const binPath = path.resolve(__dirname, "../../cat_model/monad_cat_cnn.bin");
  if (!fs.existsSync(binPath)) {
    throw new Error(`Weights binary not found at ${binPath}. Run train_cat_cnn_model.py first.`);
  }
  const weightsBuf = fs.readFileSync(binPath);
  const weightsHex = "0x" + weightsBuf.toString("hex");
  console.log(`  Loaded monad_cat_cnn.bin (${weightsBuf.length.toLocaleString()} bytes)`);

  // 1. Deploy WeightsDeployer & write SSTORE2 weights blob
  const WeightsDeployer = await hre.ethers.getContractFactory("WeightsDeployer");
  const wd = await WeightsDeployer.deploy();
  await wd.waitForDeployment();
  const wdAddr = await wd.getAddress();

  const writeTx = await wd.deploy(weightsHex);
  const writeReceipt = await writeTx.wait();
  const deployedEvent = writeReceipt.logs
    .map((l) => {
      try {
        return wd.interface.parseLog(l);
      } catch {
        return null;
      }
    })
    .find((e) => e && e.name === "WeightsDeployed");

  const weightsPtr = deployedEvent.args.pointer;
  console.log(`  WeightsDeployer:   ${wdAddr}`);
  console.log(`  SSTORE2 Pointer:   ${weightsPtr} (gas: ${writeReceipt.gasUsed.toLocaleString()})`);

  // 2. Deploy MonadCatClassifier wired to SSTORE2 weights + Native MON/USDC Uniswap V2 Pair
  const threshold = Number(process.env.CAT_THRESHOLD || "0");
  const Classifier = await hre.ethers.getContractFactory("MonadCatClassifier");
  const classifier = await Classifier.deploy(weightsPtr, usdcAddr, pairAddr, threshold);
  await classifier.waitForDeployment();
  const classifierAddr = await classifier.getAddress();

  const quote = await classifier.quoteUsdcOut();
  console.log(`  MonadCatClassifier:${classifierAddr} (threshold=${threshold})`);
  console.log(`  Current quote:     0.01 MON -> ${hre.ethers.formatUnits(quote, 6)} USDC (if CAT), else BURN 0.01 MON`);

  const { configPath } = updateCatConfig(hre.network.name, network.chainId, {
    weightsDeployer: wdAddr,
    weightsPtr,
    classifier: classifierAddr,
    weightsBytes: weightsBuf.length,
    threshold,
    submissionFeeMon: "0.01",
  });
  console.log(`  Updated ${configPath}`);

  return { weightsDeployer: wdAddr, weightsPtr, classifier: classifierAddr };
}

if (require.main === module) {
  deployModel().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}

module.exports = { deployModel };
