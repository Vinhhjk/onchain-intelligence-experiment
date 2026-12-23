const hre = require("hardhat");
const { updateCatConfig } = require("./config_io");

async function deployTokens() {
  const [deployer] = await hre.ethers.getSigners();
  const network = await hre.ethers.provider.getNetwork();
  console.log(`\n[1/3] Deploying TestUSDC on ${hre.network.name} (chainId=${network.chainId})`);
  console.log(`  Deployer: ${deployer.address}`);

  // Deploy TestUSDC (6 decimals, initial supply = 1,000,000 USDC)
  const initialUsdcSupply = hre.ethers.parseUnits("1000000", 6);
  const TestUSDC = await hre.ethers.getContractFactory("TestUSDC");
  const usdc = await TestUSDC.deploy(initialUsdcSupply);
  await usdc.waitForDeployment();
  const usdcAddr = await usdc.getAddress();
  console.log(`  TestUSDC deployed: ${usdcAddr} (initial supply: 1,000,000 USDC)`);
  console.log(`  Native MON token0: ${hre.ethers.ZeroAddress}`);

  const { configPath } = updateCatConfig(hre.network.name, network.chainId, {
    nativeMon: hre.ethers.ZeroAddress,
    usdc: usdcAddr,
  });
  console.log(`  Updated ${configPath}`);

  return { usdc: usdcAddr };
}

if (require.main === module) {
  deployTokens().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}

module.exports = { deployTokens };
