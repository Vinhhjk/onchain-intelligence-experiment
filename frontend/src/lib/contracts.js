import catConfig from "../cat_config.json";

export const SCORE_SCALE = 252783.7004;
export const BURN_ADDRESS = "0x000000000000000000000000000000000000dEaD";

export const TARGET_CHAIN_ID = 10143; // Monad Testnet

export function getContractsForChain(chainId = TARGET_CHAIN_ID) {
  const netCfg = catConfig?.networks?.monadTestnet || null;

  const classifier =
    import.meta.env.VITE_CLASSIFIER_ADDRESS ||
    netCfg?.classifier ||
    catConfig?.classifier ||
    "";

  const usdc =
    import.meta.env.VITE_USDC_ADDRESS ||
    netCfg?.usdc ||
    catConfig?.usdc ||
    "";

  const pair =
    import.meta.env.VITE_PAIR_ADDRESS ||
    netCfg?.pair ||
    catConfig?.pair ||
    "";

  return {
    networkName: "monadTestnet",
    chainId,
    classifier: classifier || null,
    usdc: usdc || null,
    pair: pair || null,
    weightsPtr: netCfg?.weightsPtr || null,
    isDeployed: Boolean(classifier && usdc && pair),
  };
}

export function getExplorerTxUrl(chainId, txHash) {
  if (chainId === 10143) return `https://testnet.monadvision.com/tx/${txHash}`;
  if (chainId === 143) return `https://monadvision.com/tx/${txHash}`;
  return null;
}

export function scoreToConfidence(scoreBigInt) {
  const score = Number(scoreBigInt);
  const logit = score / SCORE_SCALE;
  const catProb =
    logit >= 0 ? 1 / (1 + Math.exp(-logit)) : Math.exp(logit) / (1 + Math.exp(logit));
  return {
    logit,
    catProb,
    confidence: score > 0 ? catProb : 1 - catProb,
  };
}

export const CLASSIFIER_ABI = [
  {
    type: "function",
    name: "SUBMISSION_FEE",
    stateMutability: "view",
    inputs: [],
    outputs: [{ name: "", type: "uint256" }],
  },
  {
    type: "function",
    name: "threshold",
    stateMutability: "view",
    inputs: [],
    outputs: [{ name: "", type: "int256" }],
  },
  {
    type: "function",
    name: "catCount",
    stateMutability: "view",
    inputs: [],
    outputs: [{ name: "", type: "uint256" }],
  },
  {
    type: "function",
    name: "notCatCount",
    stateMutability: "view",
    inputs: [],
    outputs: [{ name: "", type: "uint256" }],
  },
  {
    type: "function",
    name: "totalMonSwapped",
    stateMutability: "view",
    inputs: [],
    outputs: [{ name: "", type: "uint256" }],
  },
  {
    type: "function",
    name: "totalUsdcOut",
    stateMutability: "view",
    inputs: [],
    outputs: [{ name: "", type: "uint256" }],
  },
  {
    type: "function",
    name: "totalMonBurned",
    stateMutability: "view",
    inputs: [],
    outputs: [{ name: "", type: "uint256" }],
  },
  {
    type: "function",
    name: "quoteUsdcOut",
    stateMutability: "view",
    inputs: [],
    outputs: [{ name: "usdcOut", type: "uint256" }],
  },
  {
    type: "function",
    name: "classify",
    stateMutability: "view",
    inputs: [{ name: "img", type: "bytes" }],
    outputs: [
      { name: "score", type: "int256" },
      { name: "isCat", type: "bool" },
    ],
  },
  {
    type: "function",
    name: "submitImage",
    stateMutability: "payable",
    inputs: [{ name: "img", type: "bytes" }],
    outputs: [
      { name: "score", type: "int256" },
      { name: "isCat", type: "bool" },
      { name: "usdcOut", type: "uint256" },
    ],
  },
  {
    type: "event",
    name: "ActionASwappedForUSDC",
    inputs: [
      { name: "sender", type: "address", indexed: true },
      { name: "imageHash", type: "bytes32", indexed: true },
      { name: "score", type: "int256", indexed: false },
      { name: "monIn", type: "uint256", indexed: false },
      { name: "usdcOut", type: "uint256", indexed: false },
      { name: "catCount", type: "uint256", indexed: false },
    ],
  },
  {
    type: "event",
    name: "ActionBBurnedMON",
    inputs: [
      { name: "sender", type: "address", indexed: true },
      { name: "imageHash", type: "bytes32", indexed: true },
      { name: "score", type: "int256", indexed: false },
      { name: "monBurned", type: "uint256", indexed: false },
      { name: "notCatCount", type: "uint256", indexed: false },
    ],
  },
];

export const ERC20_ABI = [
  {
    type: "function",
    name: "balanceOf",
    stateMutability: "view",
    inputs: [{ name: "account", type: "address" }],
    outputs: [{ name: "", type: "uint256" }],
  },
  {
    type: "function",
    name: "decimals",
    stateMutability: "view",
    inputs: [],
    outputs: [{ name: "", type: "uint8" }],
  },
  {
    type: "function",
    name: "symbol",
    stateMutability: "view",
    inputs: [],
    outputs: [{ name: "", type: "string" }],
  },
];

export const PAIR_ABI = [
  {
    type: "function",
    name: "getReserves",
    stateMutability: "view",
    inputs: [],
    outputs: [
      { name: "_reserve0", type: "uint112" },
      { name: "_reserve1", type: "uint112" },
      { name: "_blockTimestampLast", type: "uint32" },
    ],
  },
];
