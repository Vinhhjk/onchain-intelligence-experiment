const hre = require("hardhat");
const { getNetworkConfig, updateCatConfig } = require("./config_io");

const SEED_MON = "50";       // 50 native MON
const SEED_USDC = "10000";   // 10,000 USDC (initial price: 1 MON = 200 USDC)

async function deployDex(overrideAddrs = {}) {
  const [deployer] = await hre.ethers.getSigners();
  const network = await hre.ethers.provider.getNetwork();
  const existing = getNetworkConfig(hre.network.name);

  const usdcAddr = overrideAddrs.usdc || existing.usdc;
  if (!usdcAddr) {
    throw new Error("Missing usdc in cat_config.json. Run scripts/01_deploy_tokens.js first.");
  }

  console.log(`\n[2/3] Deploying Native-MON Uniswap V2 DEX & Seeding Pool on ${hre.network.name} (chainId=${network.chainId})`);

  // 1. Deploy UniswapV2Factory
  const Factory = await hre.ethers.getContractFactory("UniswapV2Factory");
  const factory = await Factory.deploy(deployer.address);
  await factory.waitForDeployment();
  const factoryAddr = await factory.getAddress();
  console.log(`  UniswapV2Factory:  ${factoryAddr}`);

  // 2. Create Native MON (address(0)) / USDC Pair
  const createTx = await factory.createPair(hre.ethers.ZeroAddress, usdcAddr);
  await createTx.wait();
  const pairAddr = await factory.getPair(hre.ethers.ZeroAddress, usdcAddr);
  console.log(`  MON/USDC Pair:     ${pairAddr} (token0=native MON, token1=USDC)`);

  // 3. Seed liquidity directly with 50 native MON + 10,000 USDC (no WMON!)
  const monAmount = hre.ethers.parseEther(SEED_MON);
  const usdcAmount = hre.ethers.parseUnits(SEED_USDC, 6);

  const usdc = await hre.ethers.getContractAt("TestUSDC", usdcAddr);
  const pair = await hre.ethers.getContractAt("UniswapV2Pair", pairAddr);

  console.log(`  Transferring ${SEED_USDC} USDC to MON/USDC pair...`);
  await (await usdc.transfer(pairAddr, usdcAmount)).wait();

  console.log(`  Sending ${SEED_MON} native MON & minting initial LP tokens...`);
  await (await pair.mint(deployer.address, { value: monAmount })).wait();

  const [reserveMon, reserveUsdc] = await pair.getReserves();
  const nativeBal = await hre.ethers.provider.getBalance(pairAddr);
  console.log(
    `  Pool seeded! Reserves: ${hre.ethers.formatEther(reserveMon)} native MON (balance=${hre.ethers.formatEther(nativeBal)}) / ${hre.ethers.formatUnits(reserveUsdc, 6)} USDC`
  );

  const { configPath } = updateCatConfig(hre.network.name, network.chainId, {
    nativeMon: hre.ethers.ZeroAddress,
    factory: factoryAddr,
    pair: pairAddr,
    seedMon: SEED_MON,
    seedUsdc: SEED_USDC,
  });
  console.log(`  Updated ${configPath}`);

  return { factory: factoryAddr, pair: pairAddr };
}

if (require.main === module) {
  deployDex().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}

module.exports = { deployDex };
