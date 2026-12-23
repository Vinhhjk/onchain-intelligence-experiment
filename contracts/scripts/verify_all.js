/**
 * Verify all deployed Solidity contracts on MonadVision (Sourcify) using `contracts/cat_config.json`.
 *
 * Usage (from `contracts/`):
 *   npm run verify:testnet
 *   # or: npx hardhat run scripts/verify_all.js --network monadTestnet
 *
 * Note: `weightsPtr` (SSTORE2) holds raw binary weights (`0x00 || monad_cat_cnn.bin`),
 * not compiled Solidity source, so it does not require verification.
 */
const hre = require("hardhat");
const { getNetworkConfig } = require("./config_io");

async function verifyOne(name, address, contract, constructorArguments) {
  console.log(`\nVerifying ${name} (${address})...`);
  try {
    await hre.run("verify:verify", {
      address,
      contract,
      constructorArguments,
    });
    console.log(`  [OK] ${name} verified!`);
    return { name, address, status: "verified" };
  } catch (err) {
    const msg = err?.message || String(err);
    if (msg.toLowerCase().includes("already verified")) {
      console.log(`  [OK] ${name} is already verified.`);
      return { name, address, status: "already verified" };
    }
    console.error(`  [WARN] ${name} verification returned: ${msg}`);
    return { name, address, status: "error", error: msg };
  }
}

async function main() {
  const netName = hre.network.name;
  const cfg = getNetworkConfig(netName);
  if (!cfg.classifier || !cfg.usdc || !cfg.factory || !cfg.pair || !cfg.weightsDeployer) {
    throw new Error(`Incomplete deployment entries for ${netName} in cat_config.json.`);
  }

  // Read feeToSetter directly from deployed UniswapV2Factory so constructor arg is guaranteed exact
  const factory = await hre.ethers.getContractAt("UniswapV2Factory", cfg.factory);
  const feeToSetter = await factory.feeToSetter();

  const initialUsdcSupply = hre.ethers.parseUnits("1000000", 6);
  const threshold = cfg.threshold ?? 0;

  const targets = [
    {
      name: "TestUSDC",
      address: cfg.usdc,
      contract: "contracts/TestUSDC.sol:TestUSDC",
      args: [initialUsdcSupply],
    },
    {
      name: "UniswapV2Factory",
      address: cfg.factory,
      contract: "contracts/uniswap-v2/UniswapV2Factory.sol:UniswapV2Factory",
      args: [feeToSetter],
    },
    {
      name: "UniswapV2Pair (MON/USDC)",
      address: cfg.pair,
      contract: "contracts/uniswap-v2/UniswapV2Pair.sol:UniswapV2Pair",
      args: [],
    },
    {
      name: "WeightsDeployer",
      address: cfg.weightsDeployer,
      contract: "contracts/SSTORE2.sol:WeightsDeployer",
      args: [],
    },
    {
      name: "MonadCatClassifier",
      address: cfg.classifier,
      contract: "contracts/MonadCatClassifier.sol:MonadCatClassifier",
      args: [cfg.weightsPtr, cfg.usdc, cfg.pair, threshold],
    },
  ];

  const results = [];
  for (const t of targets) {
    results.push(await verifyOne(t.name, t.address, t.contract, t.args));
  }

  const explorerBase =
    netName === "monadMainnet" ? "https://monadvision.com" : "https://testnet.monadvision.com";

  console.log("\n=== Verification Summary ===");
  for (const r of results) {
    console.log(`  ${r.name.padEnd(26)} | ${r.status.padEnd(16)} | ${explorerBase}/address/${r.address}`);
  }
  console.log(
    `  ${"SSTORE2 weightsPtr (raw)".padEnd(26)} | ${"n/a (data blob)".padEnd(16)} | ${explorerBase}/address/${cfg.weightsPtr}`
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
