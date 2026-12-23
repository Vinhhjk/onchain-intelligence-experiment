import React, { useCallback, useEffect, useRef, useState } from "react";
import { ConnectButton } from "@rainbow-me/rainbowkit";
import {
  useAccount,
  useBalance,
  usePublicClient,
  useReadContracts,
  useSwitchChain,
  useWriteContract,
} from "wagmi";
import { decodeEventLog, formatEther, formatUnits, parseEther } from "viem";
import {
  AlertTriangle,
  ArrowRightLeft,
  Cat,
  CheckCircle2,
  Cpu,
  ExternalLink,
  Flame,
  Image as ImageIcon,
  Loader2,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import {
  CLASSIFIER_ABI,
  ERC20_ABI,
  PAIR_ABI,
  TARGET_CHAIN_ID,
  getContractsForChain,
  getExplorerTxUrl,
  scoreToConfidence,
} from "./lib/contracts";
import { preprocessImageFile } from "./lib/imagePreprocess";
import { monadTestnet } from "./wagmi";

const SUBMISSION_FEE = parseEther("0.01");

export default function App() {
  const { address, isConnected, chainId: walletChainId } = useAccount();
  const publicClient = usePublicClient({ chainId: TARGET_CHAIN_ID });
  const { switchChain, isPending: isSwitching } = useSwitchChain();
  const { writeContractAsync } = useWriteContract();

  const isWrongNetwork = isConnected && walletChainId !== TARGET_CHAIN_ID;
  const contracts = getContractsForChain(TARGET_CHAIN_ID);
  const promptedSwitchRef = useRef(false);

  // Auto-prompt wallet to switch to Monad Testnet once upon connecting on another network
  useEffect(() => {
    if (!isConnected) {
      promptedSwitchRef.current = false;
      return;
    }
    if (isWrongNetwork && !promptedSwitchRef.current) {
      promptedSwitchRef.current = true;
      switchChain({ chainId: TARGET_CHAIN_ID });
    }
  }, [isConnected, isWrongNetwork, switchChain]);

  // Image state
  const fileInputRef = useRef(null);
  const [rawFile, setRawFile] = useState(null);
  const [cropMode, setCropMode] = useState("smart");
  const [processed, setProcessed] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [imageError, setImageError] = useState("");

  // Free preview (`eth_call` classify) & on-chain tx state
  const [preview, setPreview] = useState(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [txStatus, setTxStatus] = useState("idle"); // idle | estimating | signing | pending | confirmed | error
  const [txHash, setTxHash] = useState(null);
  const [txResult, setTxResult] = useState(null);
  const [txError, setTxError] = useState("");

  // Native MON balance on Monad Testnet
  const { data: monBalance, refetch: refetchMon } = useBalance({
    address,
    chainId: TARGET_CHAIN_ID,
    query: { enabled: Boolean(address) },
  });

  // Always batch-read live Monad Testnet pool reserves, quote, counters & user's USDC balance
  const { data: reads, refetch: refetchReads } = useReadContracts({
    contracts: contracts.isDeployed
      ? [
          { chainId: TARGET_CHAIN_ID, address: contracts.pair, abi: PAIR_ABI, functionName: "getReserves" },
          { chainId: TARGET_CHAIN_ID, address: contracts.classifier, abi: CLASSIFIER_ABI, functionName: "quoteUsdcOut" },
          { chainId: TARGET_CHAIN_ID, address: contracts.classifier, abi: CLASSIFIER_ABI, functionName: "catCount" },
          { chainId: TARGET_CHAIN_ID, address: contracts.classifier, abi: CLASSIFIER_ABI, functionName: "notCatCount" },
          { chainId: TARGET_CHAIN_ID, address: contracts.classifier, abi: CLASSIFIER_ABI, functionName: "totalMonBurned" },
          { chainId: TARGET_CHAIN_ID, address: contracts.classifier, abi: CLASSIFIER_ABI, functionName: "threshold" },
          ...(address
            ? [{ chainId: TARGET_CHAIN_ID, address: contracts.usdc, abi: ERC20_ABI, functionName: "balanceOf", args: [address] }]
            : []),
        ]
      : [],
    query: { enabled: contracts.isDeployed, refetchInterval: 10000 },
  });

  const reserves = reads?.[0]?.result;
  const quoteUsdc = reads?.[1]?.result;
  const catCount = reads?.[2]?.result;
  const notCatCount = reads?.[3]?.result;
  const totalMonBurned = reads?.[4]?.result;
  const threshold = reads?.[5]?.result ?? 0n;
  const userUsdc = address ? reads?.[6]?.result : undefined;

  // Preprocess whenever file or cropMode changes
  useEffect(() => {
    if (!rawFile) return;
    let cancelled = false;
    let createdUrl = null;

    setImageError("");
    setPreview(null);
    setTxResult(null);
    setTxError("");

    preprocessImageFile(rawFile, cropMode)
      .then((res) => {
        if (cancelled) {
          URL.revokeObjectURL(res.originalUrl);
          return;
        }
        createdUrl = res.originalUrl;
        setProcessed(res);
      })
      .catch((err) => {
        if (!cancelled) setImageError(err.message || "Failed to process image.");
      });

    return () => {
      cancelled = true;
      if (createdUrl) URL.revokeObjectURL(createdUrl);
    };
  }, [rawFile, cropMode]);

  const handleFileSelected = useCallback((file) => {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setImageError("Please upload an image file (JPG, PNG, WEBP, etc.).");
      return;
    }
    setRawFile(file);
  }, []);

  // Support Ctrl+V image paste anywhere on the page
  useEffect(() => {
    const onPaste = (e) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) handleFileSelected(file);
          break;
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [handleFileSelected]);

  const clearImage = () => {
    setRawFile(null);
    setProcessed(null);
    setPreview(null);
    setTxResult(null);
    setTxHash(null);
    setTxError("");
    setTxStatus("idle");
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  // Free read-only eth_call preview
  const handlePreview = async () => {
    if (!processed || !contracts.isDeployed || !publicClient) return;
    setPreviewLoading(true);
    setTxError("");
    try {
      const [score, isCat] = await publicClient.readContract({
        address: contracts.classifier,
        abi: CLASSIFIER_ABI,
        functionName: "classify",
        args: [processed.hex],
      });
      const stats = scoreToConfidence(score);
      setPreview({ score, isCat, ...stats });
    } catch (err) {
      setTxError(err?.shortMessage || err?.message || "Preview call failed.");
    } finally {
      setPreviewLoading(false);
    }
  };

  // Submit 1-transaction on-chain inference + 0.01 MON
  const handleSubmit = async () => {
    if (!processed || !contracts.isDeployed || !publicClient || !address) return;

    setTxError("");
    setTxResult(null);
    setTxHash(null);

    try {
      setTxStatus("estimating");
      // Estimate tight gasLimit (+5% buffer, capped at Monad's 30M tx limit)
      // because Monad charges fees on the declared gasLimit!
      let gasLimit = 24_500_000n;
      try {
        const est = await publicClient.estimateContractGas({
          address: contracts.classifier,
          abi: CLASSIFIER_ABI,
          functionName: "submitImage",
          args: [processed.hex],
          value: SUBMISSION_FEE,
          account: address,
        });
        const buffered = (est * 105n) / 100n;
        gasLimit = buffered > 30_000_000n ? 30_000_000n : buffered;
      } catch {
        // Fallback to safe 24.5M if RPC estimateGas is strict
      }

      setTxStatus("signing");
      const hash = await writeContractAsync({
        chainId: TARGET_CHAIN_ID,
        address: contracts.classifier,
        abi: CLASSIFIER_ABI,
        functionName: "submitImage",
        args: [processed.hex],
        value: SUBMISSION_FEE,
        gas: gasLimit,
      });

      setTxHash(hash);
      setTxStatus("pending");

      const receipt = await publicClient.waitForTransactionReceipt({ hash });

      // Decode ActionASwappedForUSDC or ActionBBurnedMON event from receipt logs
      let parsed = null;
      for (const log of receipt.logs) {
        if (log.address.toLowerCase() !== contracts.classifier.toLowerCase()) continue;
        try {
          const decoded = decodeEventLog({
            abi: CLASSIFIER_ABI,
            data: log.data,
            topics: log.topics,
          });
          if (decoded.eventName === "ActionASwappedForUSDC") {
            parsed = {
              isCat: true,
              score: decoded.args.score,
              monIn: decoded.args.monIn,
              usdcOut: decoded.args.usdcOut,
            };
          } else if (decoded.eventName === "ActionBBurnedMON") {
            parsed = {
              isCat: false,
              score: decoded.args.score,
              monBurned: decoded.args.monBurned,
            };
          }
        } catch {
          // Ignore non-matching logs
        }
      }

      const confStats = parsed ? scoreToConfidence(parsed.score) : null;
      setTxResult({
        ...(parsed || {}),
        ...(confStats || {}),
        gasUsed: receipt.gasUsed,
        blockNumber: receipt.blockNumber,
        txHash: hash,
      });
      setTxStatus("confirmed");
      refetchReads();
      refetchMon();
    } catch (err) {
      setTxStatus("error");
      setTxError(err?.shortMessage || err?.message || "Transaction failed or rejected.");
    }
  };

  const explorerUrl = txHash ? getExplorerTxUrl(TARGET_CHAIN_ID, txHash) : null;

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Navbar */}
      <header className="sticky top-0 z-20 border-b border-monad-border/80 bg-monad-bg/80 backdrop-blur-md">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-monad-purple/20 ring-1 ring-monad-purple/40">
              <Cat className="h-5 w-5 text-monad-purpleLight" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-white sm:text-lg">
                Monad On-Chain Cat AI
              </h1>
              <p className="text-xs text-slate-400">
                9-Layer Quantized CNN • 100% On-Chain in 1 Tx
              </p>
            </div>
          </div>
          <ConnectButton showBalance={false} chainStatus="icon" />
        </div>
      </header>

      <main className="mx-auto w-full max-w-5xl flex-1 px-4 py-8 sm:px-6">
        {/* Hero / Rule Banner */}
        <div className="mb-6 rounded-2xl border border-monad-border bg-monad-card/80 p-5 sm:p-6">
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-monad-purple/15 px-3 py-1 text-xs font-medium text-monad-purpleLight ring-1 ring-monad-purple/30">
                <Cpu className="h-3.5 w-3.5" />
                MCNN v3 • 15.3 KB SSTORE2 • 414k MACs
              </span>
              <h2 className="mt-2.5 text-2xl font-bold text-white sm:text-3xl">
                Submit a Photo + <span className="text-monad-purpleLight">0.01 MON</span>
              </h2>
              <p className="mt-1 text-sm text-slate-400">
                The smart contract runs a real Convolutional Neural Network inside the EVM and acts atomically:
              </p>
            </div>
            <div className="flex flex-col gap-2 text-xs sm:min-w-[250px]">
              <div className="flex items-center gap-2 rounded-xl border border-emerald-500/25 bg-emerald-500/10 px-3.5 py-2 text-emerald-300">
                <ArrowRightLeft className="h-4 w-4 shrink-0" />
                <span>
                  <strong>If Cat:</strong> Swap 0.01 MON →{" "}
                  {quoteUsdc ? `~${Number(formatUnits(quoteUsdc, 6)).toFixed(4)} USDC` : "USDC"}
                </span>
              </div>
              <div className="flex items-center gap-2 rounded-xl border border-rose-500/25 bg-rose-500/10 px-3.5 py-2 text-rose-300">
                <Flame className="h-4 w-4 shrink-0" />
                <span>
                  <strong>If Not Cat:</strong> Permanently burn 0.01 MON
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* Wrong network prompt banner */}
        {isWrongNetwork && (
          <div className="mb-6 flex flex-col items-start justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 text-sm text-amber-200 sm:flex-row sm:items-center">
            <div className="flex items-start gap-3">
              <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
              <div>
                <p className="font-semibold text-amber-100">
                  Wrong Network (chainId {walletChainId}) — Switch to {monadTestnet.name}
                </p>
                <p className="mt-0.5 text-xs text-amber-200/80">
                  This experiment is deployed on Monad Testnet (chainId 10143). Switch networks to submit images.
                </p>
              </div>
            </div>
            <button
              type="button"
              disabled={isSwitching}
              onClick={() => switchChain({ chainId: TARGET_CHAIN_ID })}
              className="shrink-0 rounded-lg bg-amber-400 px-3.5 py-2 text-xs font-bold text-slate-950 transition hover:bg-amber-300 disabled:opacity-50"
            >
              {isSwitching ? "Switching..." : "Switch to Monad Testnet"}
            </button>
          </div>
        )}

        {/* Stats Row */}
        <div className="mb-6 grid grid-cols-2 gap-3 sm:grid-cols-4">
          <StatCard
            label="MON / USDC Pool"
            value={
              reserves
                ? `${Number(formatEther(reserves[0])).toFixed(2)} MON`
                : "—"
            }
            sub={
              reserves
                ? `${Number(formatUnits(reserves[1], 6)).toLocaleString(undefined, { maximumFractionDigits: 2 })} USDC`
                : "Not connected"
            }
          />
          <StatCard
            label="Your Balances"
            value={
              monBalance
                ? `${Number(formatEther(monBalance.value)).toFixed(3)} MON`
                : "—"
            }
            sub={
              userUsdc !== undefined
                ? `${Number(formatUnits(userUsdc, 6)).toFixed(4)} USDC`
                : "Connect wallet"
            }
          />
          <StatCard
            label="Cats Swapped (A)"
            value={catCount !== undefined ? catCount.toString() : "—"}
            sub={quoteUsdc ? `Quote: ${Number(formatUnits(quoteUsdc, 6)).toFixed(4)} USDC` : "0.01 MON swap"}
            accent="emerald"
          />
          <StatCard
            label="Non-Cats Burned (B)"
            value={notCatCount !== undefined ? notCatCount.toString() : "—"}
            sub={
              totalMonBurned !== undefined
                ? `${Number(formatEther(totalMonBurned)).toFixed(2)} MON burned`
                : "Sent to 0x...dEaD"
            }
            accent="rose"
          />
        </div>

        {/* Main Upload + Action Grid */}
        <div className="grid gap-6 lg:grid-cols-5">
          {/* Left: Dropzone & Image Preview */}
          <div className="rounded-2xl border border-monad-border bg-monad-card/90 p-5 lg:col-span-3">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <h3 className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-slate-300">
                <ImageIcon className="h-4 w-4 text-monad-purpleLight" />
                1. Upload Image
              </h3>
              {/* Crop Mode Switcher */}
              <div className="inline-flex rounded-lg border border-monad-border bg-monad-bg p-0.5 text-xs">
                {[
                  { id: "smart", label: "Smart Crop" },
                  { id: "center", label: "Center" },
                  { id: "stretch", label: "Stretch" },
                ].map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setCropMode(m.id)}
                    className={`rounded-md px-2.5 py-1 font-medium transition ${
                      cropMode === m.id
                        ? "bg-monad-purple text-white shadow"
                        : "text-slate-400 hover:text-white"
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </div>

            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => handleFileSelected(e.target.files?.[0])}
            />

            {!processed ? (
              <div
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDragging(false);
                  handleFileSelected(e.dataTransfer.files?.[0]);
                }}
                className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-14 text-center transition ${
                  isDragging
                    ? "border-monad-purple bg-monad-purple/15"
                    : "border-monad-border bg-monad-bg/60 hover:border-monad-purple/60 hover:bg-monad-purple/5"
                }`}
              >
                <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-full bg-monad-purple/15 text-monad-purpleLight">
                  <Upload className="h-6 w-6" />
                </div>
                <p className="text-sm font-semibold text-white">
                  Drag & drop any image here, or click to browse
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  JPG, PNG, WEBP of any size (or paste with Ctrl+V) — auto-resized to 32×32 RGB
                </p>
              </div>
            ) : (
              <div className="space-y-4">
                <div className="grid grid-cols-2 gap-4">
                  <div className="relative overflow-hidden rounded-xl border border-monad-border bg-monad-bg p-2">
                    <div className="mb-1.5 flex items-center justify-between text-xs text-slate-400">
                      <span>Original ({processed.width}×{processed.height})</span>
                      <button
                        type="button"
                        onClick={clearImage}
                        className="rounded p-0.5 text-slate-400 hover:bg-white/10 hover:text-white"
                        title="Remove image"
                      >
                        <X className="h-4 w-4" />
                      </button>
                    </div>
                    <img
                      src={processed.originalUrl}
                      alt="Uploaded original"
                      className="h-48 w-full rounded-lg object-contain bg-black/40"
                    />
                  </div>
                  <div className="overflow-hidden rounded-xl border border-monad-border bg-monad-bg p-2">
                    <div className="mb-1.5 flex items-center justify-between text-xs text-slate-400">
                      <span>On-Chain Input (32×32)</span>
                      <span className="font-mono text-[11px] text-monad-purpleLight">3,072 B</span>
                    </div>
                    <img
                      src={processed.preview32Url}
                      alt="32x32 model input"
                      className="pixelated h-48 w-full rounded-lg object-contain bg-black/40"
                    />
                  </div>
                </div>

                <div className="flex items-center justify-between rounded-lg bg-monad-bg/80 px-3 py-2 text-xs text-slate-400">
                  <span className="truncate font-mono">{processed.fileName}</span>
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="ml-3 shrink-0 font-medium text-monad-purpleLight hover:underline"
                  >
                    Change photo
                  </button>
                </div>
              </div>
            )}

            {imageError && (
              <p className="mt-3 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
                {imageError}
              </p>
            )}
          </div>

          {/* Right: Preview & Submit Card */}
          <div className="flex flex-col justify-between rounded-2xl border border-monad-border bg-monad-card/90 p-5 lg:col-span-2">
            <div>
              <h3 className="mb-4 flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-slate-300">
                <Sparkles className="h-4 w-4 text-monad-purpleLight" />
                2. Run On-Chain AI
              </h3>

              {/* Optional Free Preview Box */}
              <div className="mb-4 rounded-xl border border-monad-border bg-monad-bg/70 p-3.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-slate-300">
                    Free RPC Preview (<code className="text-slate-400">classify()</code>)
                  </span>
                  <button
                    type="button"
                    disabled={!processed || !contracts.isDeployed || previewLoading}
                    onClick={handlePreview}
                    className="rounded-lg bg-white/10 px-2.5 py-1 text-xs font-medium text-white transition hover:bg-white/20 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    {previewLoading ? "Running..." : "Preview (0 gas)"}
                  </button>
                </div>

                {preview ? (
                  <div className="mt-3 space-y-1.5 border-t border-monad-border pt-2.5 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="text-slate-400">Predicted Outcome</span>
                      <span
                        className={`font-bold ${
                          preview.isCat ? "text-emerald-400" : "text-rose-400"
                        }`}
                      >
                        {preview.isCat ? "CAT → Swap for USDC" : "NOT CAT → Burn MON"}
                      </span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-slate-400">Confidence</span>
                      <span className="font-mono text-white">
                        {(preview.confidence * 100).toFixed(1)}% (Cat: {(preview.catProb * 100).toFixed(1)}%)
                      </span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-slate-400">Raw Int256 Score</span>
                      <span className="font-mono text-slate-300">
                        {preview.score >= 0n ? `+${preview.score.toString()}` : preview.score.toString()}
                        {" "}(thr: {threshold.toString()})
                      </span>
                    </div>
                  </div>
                ) : (
                  <p className="mt-2 text-xs text-slate-500">
                    Optional: check what the contract will decide before spending 0.01 MON.
                  </p>
                )}
              </div>

              {/* Transaction Result Card */}
              {txResult && (
                <div
                  className={`mb-4 rounded-xl border p-4 ${
                    txResult.isCat
                      ? "border-emerald-500/40 bg-emerald-500/10"
                      : "border-rose-500/40 bg-rose-500/10"
                  }`}
                >
                  <div className="flex items-center gap-2">
                    <CheckCircle2
                      className={`h-5 w-5 ${txResult.isCat ? "text-emerald-400" : "text-rose-400"}`}
                    />
                    <span className="font-bold text-white">
                      {txResult.isCat ? "Action A: Cat Swapped!" : "Action B: Not a Cat — Burned!"}
                    </span>
                  </div>
                  <p className="mt-1.5 text-sm text-slate-200">
                    {txResult.isCat
                      ? `Swapped 0.01 MON → +${Number(formatUnits(txResult.usdcOut || 0n, 6)).toFixed(6)} USDC sent to your wallet.`
                      : "0.01 MON was permanently burned to 0x000...dEaD."}
                  </p>
                  <div className="mt-2.5 space-y-1 text-xs text-slate-300 font-mono">
                    {txResult.score !== undefined && (
                      <div>
                        Score: {txResult.score >= 0n ? `+${txResult.score}` : txResult.score.toString()}
                        {txResult.confidence !== undefined &&
                          ` (${(txResult.confidence * 100).toFixed(1)}% conf)`}
                      </div>
                    )}
                    <div>Gas Used: {txResult.gasUsed.toLocaleString()} / 30,000,000</div>
                  </div>
                  {explorerUrl && (
                    <a
                      href={explorerUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="mt-2.5 inline-flex items-center gap-1 text-xs font-medium text-monad-purpleLight hover:underline"
                    >
                      View on MonadVision <ExternalLink className="h-3.5 w-3.5" />
                    </a>
                  )}
                </div>
              )}

              {txError && (
                <div className="mb-4 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200 break-words">
                  {txError}
                </div>
              )}
            </div>

            {/* Submit CTA */}
            <div className="space-y-2.5">
              {!isConnected ? (
                <div className="flex justify-center rounded-xl border border-monad-border bg-monad-bg/80 p-3">
                  <ConnectButton label="Connect Wallet to Submit" />
                </div>
              ) : isWrongNetwork ? (
                <button
                  type="button"
                  disabled={isSwitching}
                  onClick={() => switchChain({ chainId: TARGET_CHAIN_ID })}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-amber-400 px-4 py-3.5 text-sm font-bold text-slate-950 shadow-lg transition hover:bg-amber-300 disabled:opacity-50"
                >
                  <AlertTriangle className="h-4 w-4" />
                  {isSwitching ? "Switching Network..." : "Switch to Monad Testnet"}
                </button>
              ) : (
                <button
                  type="button"
                  disabled={
                    !processed ||
                    !contracts.isDeployed ||
                    txStatus === "estimating" ||
                    txStatus === "signing" ||
                    txStatus === "pending"
                  }
                  onClick={handleSubmit}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-monad-purple px-4 py-3.5 text-sm font-semibold text-white shadow-lg shadow-monad-purple/25 transition hover:bg-monad-purple/90 disabled:cursor-not-allowed disabled:opacity-45"
                >
                  {txStatus === "estimating" && (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" /> Estimating Gas...
                    </>
                  )}
                  {txStatus === "signing" && (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" /> Confirm in Wallet...
                    </>
                  )}
                  {txStatus === "pending" && (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" /> Executing CNN On-Chain...
                    </>
                  )}
                  {(txStatus === "idle" || txStatus === "confirmed" || txStatus === "error") && (
                    <>
                      <Cat className="h-4 w-4" /> Submit Image + 0.01 MON
                    </>
                  )}
                </button>
              )}
              <p className="text-center text-[11px] text-slate-500">
                Tight +5% gasLimit auto-estimated for Monad&apos;s gasLimit fee model (~23M gas).
              </p>
            </div>
          </div>
        </div>

        {/* Footer Contract Info */}
        {contracts.isDeployed && (
          <footer className="mt-8 rounded-xl border border-monad-border/60 bg-monad-card/40 px-4 py-3 text-xs text-slate-400">
            <div className="flex flex-wrap items-center justify-between gap-2 font-mono">
              <span>Classifier: {contracts.classifier}</span>
              <span>Pool (MON/USDC): {contracts.pair}</span>
              <span>USDC: {contracts.usdc}</span>
            </div>
          </footer>
        )}
      </main>
    </div>
  );
}

function StatCard({ label, value, sub, accent }) {
  const valueColor =
    accent === "emerald"
      ? "text-emerald-400"
      : accent === "rose"
      ? "text-rose-400"
      : "text-white";
  return (
    <div className="rounded-xl border border-monad-border bg-monad-card/80 p-3.5">
      <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">{label}</div>
      <div className={`mt-1 text-lg font-bold ${valueColor}`}>{value}</div>
      <div className="mt-0.5 truncate text-xs text-slate-500">{sub}</div>
    </div>
  );
}
