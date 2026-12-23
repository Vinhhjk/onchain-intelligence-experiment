import { getDefaultConfig } from "@rainbow-me/rainbowkit";
import { defineChain } from "viem";

export const monadTestnet = defineChain({
  id: 10143,
  name: "Monad Testnet",
  nativeCurrency: { name: "Monad", symbol: "MON", decimals: 18 },
  rpcUrls: {
    default: { http: ["https://testnet-rpc.monad.xyz"] },
  },
  blockExplorers: {
    default: { name: "MonadVision Testnet", url: "https://testnet.monadvision.com" },
  },
  testnet: true,
});

export const wagmiConfig = getDefaultConfig({
  appName: "Monad On-Chain Cat AI",
  projectId: import.meta.env.VITE_WALLETCONNECT_PROJECT_ID || "demo-monad-cat-ai-project-id",
  chains: [monadTestnet],
  ssr: false,
});
