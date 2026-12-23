/**
 * Full end-to-end deployment:
 *   1. TestUSDC
 *   2. Native-MON UniswapV2Factory + MON/USDC Pair seeded with 50 native MON & 10,000 USDC
 *   3. SSTORE2 model weights (`monad_cat_cnn.bin`) + MonadCatClassifier
 *
 * Writes all deployed addresses to `contracts/cat_config.json`.
 */
const { deployTokens } = require("./01_deploy_tokens");
const { deployDex } = require("./02_deploy_dex");
const { deployModel } = require("./03_deploy_model");

async function main() {
  const tokens = await deployTokens();
  const dex = await deployDex(tokens);
  await deployModel({ ...tokens, ...dex });
  console.log("\nAll contracts deployed and recorded in contracts/cat_config.json!");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
