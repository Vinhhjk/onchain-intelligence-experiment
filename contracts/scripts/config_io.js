const fs = require("fs");
const path = require("path");

const CONFIG_PATH = path.resolve(__dirname, "../cat_config.json");
const FRONTEND_CONFIG_PATH = path.resolve(__dirname, "../../frontend/src/cat_config.json");

function readCatConfig() {
  if (!fs.existsSync(CONFIG_PATH)) {
    return { networks: {} };
  }
  const raw = JSON.parse(fs.readFileSync(CONFIG_PATH, "utf-8"));
  if (!raw.networks) raw.networks = {};
  return raw;
}

function getNetworkConfig(networkName) {
  const cfg = readCatConfig();
  return cfg.networks[networkName] || {};
}

function updateCatConfig(networkName, chainId, patch) {
  const cfg = readCatConfig();
  const prevNet = cfg.networks[networkName] || {};
  const nextNet = {
    ...prevNet,
    network: networkName,
    chainId: Number(chainId),
    ...patch,
    updatedAt: new Date().toISOString(),
  };

  cfg.activeNetwork = networkName;
  cfg.chainId = Number(chainId);
  cfg.networks[networkName] = nextNet;

  // Mirror active network's addresses at top-level for easy reading
  for (const key of [
    "nativeMon",
    "usdc",
    "factory",
    "pair",
    "weightsDeployer",
    "weightsPtr",
    "classifier",
    "threshold",
    "submissionFeeMon",
    "seedMon",
    "seedUsdc",
  ]) {
    if (nextNet[key] !== undefined) {
      cfg[key] = nextNet[key];
    }
  }
  cfg.updatedAt = nextNet.updatedAt;

  const payload = JSON.stringify(cfg, null, 2) + "\n";
  fs.writeFileSync(CONFIG_PATH, payload, "utf-8");

  // Also mirror into frontend/src/cat_config.json so standalone Netlify builds stay synced
  const frontendSrcDir = path.dirname(FRONTEND_CONFIG_PATH);
  if (fs.existsSync(frontendSrcDir)) {
    fs.writeFileSync(FRONTEND_CONFIG_PATH, payload, "utf-8");
  }
  return { configPath: CONFIG_PATH, networkConfig: nextNet };
}

module.exports = {
  CONFIG_PATH,
  readCatConfig,
  getNetworkConfig,
  updateCatConfig,
};
