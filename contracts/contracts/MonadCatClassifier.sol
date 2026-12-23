// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

interface IUniswapV2PairNative {
    function token0() external view returns (address);
    function token1() external view returns (address);
    function getReserves() external view returns (uint112 reserve0, uint112 reserve1, uint32 blockTimestampLast);
    function swap(uint256 amount0Out, uint256 amount1Out, address to, bytes calldata data) external payable;
}

/// @title MonadCatClassifier (MCNN v3 — 1-Tx On-Chain Cat CNN + Uniswap V2 Swap / Burn)
/// @notice Executes the 9-layer quantized MobileNet-style CNN (`monad_cat_cnn.bin`, 15,316 bytes,
///         414,336 MACs) completely on-chain in pure int256 integer arithmetic inside 1 Monad transaction.
///         Requires exactly 0.01 MON (`msg.value == 0.01 ether`):
///         - If CAT (`score > threshold`):     Action A — swaps 0.01 MON for USDC on the Uniswap V2 pool -> user
///         - If NOT CAT (`score <= threshold`): Action B — permanently burns the 0.01 MON to `0x...dEaD`
contract MonadCatClassifier {
    // -------------------------------------------------------------------------
    // Constants matching `monad_cat_cnn.bin` (MCNN v3) & Action rules
    // -------------------------------------------------------------------------
    uint256 public constant INPUT_BYTES = 3072;        // 3 x 32 x 32 uint8 RGB (CHW)
    uint256 public constant WEIGHTS_BYTES = 15316;     // Exact size of monad_cat_cnn.bin
    uint256 public constant SUBMISSION_FEE = 0.01 ether; // 0.01 MON required per submission
    address public constant BURN_ADDRESS = 0x000000000000000000000000000000000000dEaD;

    uint256 internal constant MAGIC_MCNN_V3_9 = 0x4d434e4e0309; // "MCNN", ver=3, layers=9

    // Exact byte offsets inside `monad_cat_cnn.bin` (from monad_cat_cnn_meta.json)
    uint256 internal constant OFF_CONV1_W = 16;
    uint256 internal constant OFF_CONV1_B = 448;
    uint256 internal constant OFF_DW2_W   = 512;
    uint256 internal constant OFF_DW2_B   = 656;
    uint256 internal constant OFF_PW2_W   = 720;
    uint256 internal constant OFF_PW2_B   = 1232;
    uint256 internal constant OFF_DW2B_W  = 1360;
    uint256 internal constant OFF_DW2B_B  = 1648;
    uint256 internal constant OFF_PW2B_W  = 1776;
    uint256 internal constant OFF_PW2B_B  = 2800;
    uint256 internal constant OFF_DW3_W   = 2928;
    uint256 internal constant OFF_DW3_B   = 3216;
    uint256 internal constant OFF_PW3_W   = 3344;
    uint256 internal constant OFF_PW3_B   = 5392;
    uint256 internal constant OFF_DW4_W   = 5648;
    uint256 internal constant OFF_DW4_B   = 6224;
    uint256 internal constant OFF_PW4_W   = 6480;
    uint256 internal constant OFF_PW4_B   = 14672;
    uint256 internal constant OFF_FC_W    = 15184;
    uint256 internal constant OFF_FC_B    = 15312;

    // -------------------------------------------------------------------------
    // Immutables, State & Events
    // -------------------------------------------------------------------------
    address public immutable weightsPtr;
    address public immutable usdc;
    address public immutable pair; // Native MON (token0 = address(0)) / USDC (token1 = usdc) pool

    address public owner;
    int256 public threshold; // 0 = 50% balanced; e.g. 214_183 = 70% confidence

    uint256 public catCount;
    uint256 public notCatCount;
    uint256 public totalMonSwapped;
    uint256 public totalUsdcOut;
    uint256 public totalMonBurned;

    event ActionASwappedForUSDC(
        address indexed sender,
        bytes32 indexed imageHash,
        int256 score,
        uint256 monIn,
        uint256 usdcOut,
        uint256 catCount
    );
    event ActionBBurnedMON(
        address indexed sender,
        bytes32 indexed imageHash,
        int256 score,
        uint256 monBurned,
        uint256 notCatCount
    );
    event ThresholdUpdated(int256 oldThreshold, int256 newThreshold);

    error InvalidInputLength(uint256 got, uint256 expected);
    error InvalidSubmissionFee(uint256 got, uint256 expected);
    error InvalidWeightsBlob();
    error InvalidPair();
    error InsufficientLiquidity();
    error BurnFailed();
    error Unauthorized();

    constructor(address _weightsPtr, address _usdc, address _pair, int256 _threshold) {
        // 1. Validate the SSTORE2 pointer holds a valid MCNN v3 (15,316-byte) blob
        if (_weightsPtr == address(0) || _weightsPtr.code.length != WEIGHTS_BYTES + 1) {
            revert InvalidWeightsBlob();
        }
        uint256 headerPrefix;
        assembly {
            extcodecopy(_weightsPtr, 0x00, 1, 6)
            headerPrefix := shr(208, mload(0x00))
        }
        if (headerPrefix != MAGIC_MCNN_V3_9) revert InvalidWeightsBlob();

        // 2. Validate Uniswap V2 pair is Native MON (token0 == address(0)) / USDC (token1 == _usdc)
        if (_usdc == address(0) || _pair == address(0)) revert InvalidPair();
        if (
            IUniswapV2PairNative(_pair).token0() != address(0) ||
            IUniswapV2PairNative(_pair).token1() != _usdc
        ) {
            revert InvalidPair();
        }

        weightsPtr = _weightsPtr;
        usdc = _usdc;
        pair = _pair;
        owner = msg.sender;
        threshold = _threshold;
    }

    /// @notice Update the integer score threshold for Action A (0 = 50% confidence).
    function setThreshold(int256 newThreshold) external {
        if (msg.sender != owner) revert Unauthorized();
        emit ThresholdUpdated(threshold, newThreshold);
        threshold = newThreshold;
    }

    /// @notice Quote how much USDC `0.01 MON` currently buys on the native MON/USDC Uniswap V2 pool.
    function quoteUsdcOut() public view returns (uint256 usdcOut) {
        (uint112 reserveMon, uint112 reserveUsdc, ) = IUniswapV2PairNative(pair).getReserves();
        if (reserveMon == 0 || reserveUsdc == 0) return 0;
        uint256 amountInWithFee = SUBMISSION_FEE * 997;
        usdcOut = (amountInWithFee * uint256(reserveUsdc)) / (uint256(reserveMon) * 1000 + amountInWithFee);
    }

    /// @notice Free read-only (`eth_call`) inference to preview the exact on-chain integer score.
    function classify(bytes calldata img) public view returns (int256 score, bool isCat) {
        if (img.length != INPUT_BYTES) revert InvalidInputLength(img.length, INPUT_BYTES);
        score = _inferMCNNv3(img);
        isCat = score > threshold;
    }

    /// @notice Submit a 32x32x3 RGB image (3,072 bytes CHW) with 0.01 MON:
    ///         - CAT:     Action A — swap 0.01 MON -> USDC on Uniswap V2 and send USDC to msg.sender
    ///         - NOT CAT: Action B — burn 0.01 MON to 0x...dEaD
    function submitImage(bytes calldata img) external payable returns (int256 score, bool isCat, uint256 usdcOut) {
        if (msg.value != SUBMISSION_FEE) revert InvalidSubmissionFee(msg.value, SUBMISSION_FEE);
        if (img.length != INPUT_BYTES) revert InvalidInputLength(img.length, INPUT_BYTES);

        score = _inferMCNNv3(img);
        isCat = score > threshold;
        bytes32 imageHash = keccak256(img);

        if (isCat) {
            usdcOut = _actionASwapMonForUsdc(msg.sender, imageHash, score);
        } else {
            _actionBBurnMon(msg.sender, imageHash, score);
        }
    }

    /// @notice Action A: Swap native 0.01 MON directly for USDC on the native MON/USDC pair -> `sender`.
    function _actionASwapMonForUsdc(
        address sender,
        bytes32 imageHash,
        int256 score
    ) internal virtual returns (uint256 usdcOut) {
        usdcOut = quoteUsdcOut();
        if (usdcOut == 0) revert InsufficientLiquidity();

        // Native MON is token0 (address(0)), USDC is token1 -> send 0.01 native MON and receive usdcOut
        IUniswapV2PairNative(pair).swap{value: SUBMISSION_FEE}(0, usdcOut, sender, new bytes(0));

        unchecked {
            ++catCount;
            totalMonSwapped += SUBMISSION_FEE;
            totalUsdcOut += usdcOut;
        }
        emit ActionASwappedForUSDC(sender, imageHash, score, SUBMISSION_FEE, usdcOut, catCount);
    }

    /// @notice Action B: Permanently burn 0.01 MON by sending to `0x...dEaD`.
    function _actionBBurnMon(address sender, bytes32 imageHash, int256 score) internal virtual {
        (bool ok, ) = BURN_ADDRESS.call{value: SUBMISSION_FEE}("");
        if (!ok) revert BurnFailed();

        unchecked {
            ++notCatCount;
            totalMonBurned += SUBMISSION_FEE;
        }
        emit ActionBBurnedMON(sender, imageHash, score, SUBMISSION_FEE, notCatCount);
    }

    // -------------------------------------------------------------------------
    // Bit-Exact Int256 Inference Engine for MCNN v3 (Inline Yul)
    // -------------------------------------------------------------------------
    function _inferMCNNv3(bytes calldata img) internal view returns (int256 score) {
        address ptr = weightsPtr;

        assembly {
            // Allocate fixed workspace memory once:
            //   imgMem   :   3,072 bytes (3 x 32 x 32 uint8 RGB)
            //   wBase    :  15,328 bytes (monad_cat_cnn.bin, padded to 32B)
            //   patchMem :     864 bytes (27 words for conv1 / 9 words for DW neighbor ptrs)
            //   bufA     : 131,072 bytes (4,096 words = max layer size 16x16x16 HWC)
            //   bufB     :  65,536 bytes (2,048 words = max layer size 8x8x32 HWC)
            let imgMem := mload(0x40)
            let wBase := add(imgMem, 3072)
            let patchMem := add(wBase, 15328)
            let bufA := add(patchMem, 864)
            let bufB := add(bufA, 131072)
            mstore(0x40, add(bufB, 65536))

            calldatacopy(imgMem, img.offset, 3072)
            extcodecopy(ptr, wBase, 1, 15316)

            let hdr := mload(wBase)

            function dot16(acc, xPtr, wWord) -> outAcc {
                outAcc := acc
                outAcc := add(outAcc, mul(mload(xPtr), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 32)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 64)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 96)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 128)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 160)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 192)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 224)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 256)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 288)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 320)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 352)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 384)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 416)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 448)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 480)), sar(248, wWord)))
            }

            function dot11(acc, xPtr, wWord) -> outAcc {
                outAcc := acc
                outAcc := add(outAcc, mul(mload(xPtr), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 32)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 64)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 96)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 128)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 160)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 192)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 224)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 256)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 288)), sar(248, wWord)))
                wWord := shl(8, wWord)
                outAcc := add(outAcc, mul(mload(add(xPtr, 320)), sar(248, wWord)))
            }

            function runConv1(imgPtr, patchPtr, dst, wPtr, bPtr, shift) {
                let outPtr := dst
                for { let oy := 0 } lt(oy, 16) { oy := add(oy, 1) } {
                    let baseY := sub(shl(1, oy), 1)
                    for { let ox := 0 } lt(ox, 16) { ox := add(ox, 1) } {
                        let baseX := sub(shl(1, ox), 1)

                        let pOut := patchPtr
                        for { let ci := 0 } lt(ci, 3) { ci := add(ci, 1) } {
                            let cBase := add(imgPtr, shl(10, ci))
                            for { let ky := 0 } lt(ky, 3) { ky := add(ky, 1) } {
                                let iy := add(baseY, ky)
                                let yValid := lt(iy, 32)
                                let rowBase := add(cBase, shl(5, iy))
                                for { let kx := 0 } lt(kx, 3) { kx := add(kx, 1) } {
                                    let ix := add(baseX, kx)
                                    let px := 0
                                    if and(yValid, lt(ix, 32)) {
                                        px := byte(0, mload(add(rowBase, ix)))
                                    }
                                    mstore(pOut, px)
                                    pOut := add(pOut, 32)
                                }
                            }
                        }

                        let wCur := wPtr
                        let bCur := bPtr
                        for { let co := 0 } lt(co, 16) { co := add(co, 1) } {
                            let acc := sar(224, mload(bCur))
                            let wWord := mload(wCur)
                            acc := dot16(acc, patchPtr, wWord)
                            acc := dot11(acc, add(patchPtr, 512), shl(128, wWord))
                            let val := 0
                            if sgt(acc, 0) {
                                val := shr(shift, acc)
                            }
                            mstore(outPtr, val)
                            outPtr := add(outPtr, 32)
                            wCur := add(wCur, 27)
                            bCur := add(bCur, 4)
                        }
                    }
                }
            }

            // cfg packs: [hIn(8b) | hOut(8b) | c(8b) | stride(8b) | shift(8b)]
            function runDepthwise(src, dst, nbPtr, wPtr, bPtr, cfg) {
                let shift := and(cfg, 0xff)
                let stride := and(shr(8, cfg), 0xff)
                let cBytes := shl(5, and(shr(16, cfg), 0xff))
                let hOut := and(shr(24, cfg), 0xff)
                let hIn := and(shr(32, cfg), 0xff)
                let rowBytes := mul(hIn, cBytes)
                let outPtr := dst

                for { let oy := 0 } lt(oy, hOut) { oy := add(oy, 1) } {
                    let baseY := sub(mul(oy, stride), 1)
                    for { let ox := 0 } lt(ox, hOut) { ox := add(ox, 1) } {
                        let baseX := sub(mul(ox, stride), 1)

                        let nCur := nbPtr
                        for { let ky := 0 } lt(ky, 3) { ky := add(ky, 1) } {
                            let iy := add(baseY, ky)
                            let yValid := lt(iy, hIn)
                            let rowPtr := add(src, mul(iy, rowBytes))
                            for { let kx := 0 } lt(kx, 3) { kx := add(kx, 1) } {
                                let ix := add(baseX, kx)
                                let p := 0
                                if and(yValid, lt(ix, hIn)) {
                                    p := add(rowPtr, mul(ix, cBytes))
                                }
                                mstore(nCur, p)
                                nCur := add(nCur, 32)
                            }
                        }

                        let wCur := wPtr
                        let bCur := bPtr
                        for { let cOff := 0 } lt(cOff, cBytes) { cOff := add(cOff, 32) } {
                            let acc := sar(224, mload(bCur))
                            let wWord := mload(wCur)

                            let p := mload(nbPtr)
                            if p { acc := add(acc, mul(mload(add(p, cOff)), sar(248, wWord))) }
                            wWord := shl(8, wWord)
                            p := mload(add(nbPtr, 32))
                            if p { acc := add(acc, mul(mload(add(p, cOff)), sar(248, wWord))) }
                            wWord := shl(8, wWord)
                            p := mload(add(nbPtr, 64))
                            if p { acc := add(acc, mul(mload(add(p, cOff)), sar(248, wWord))) }
                            wWord := shl(8, wWord)
                            p := mload(add(nbPtr, 96))
                            if p { acc := add(acc, mul(mload(add(p, cOff)), sar(248, wWord))) }
                            wWord := shl(8, wWord)
                            p := mload(add(nbPtr, 128))
                            if p { acc := add(acc, mul(mload(add(p, cOff)), sar(248, wWord))) }
                            wWord := shl(8, wWord)
                            p := mload(add(nbPtr, 160))
                            if p { acc := add(acc, mul(mload(add(p, cOff)), sar(248, wWord))) }
                            wWord := shl(8, wWord)
                            p := mload(add(nbPtr, 192))
                            if p { acc := add(acc, mul(mload(add(p, cOff)), sar(248, wWord))) }
                            wWord := shl(8, wWord)
                            p := mload(add(nbPtr, 224))
                            if p { acc := add(acc, mul(mload(add(p, cOff)), sar(248, wWord))) }
                            wWord := shl(8, wWord)
                            p := mload(add(nbPtr, 256))
                            if p { acc := add(acc, mul(mload(add(p, cOff)), sar(248, wWord))) }

                            let val := 0
                            if sgt(acc, 0) {
                                val := shr(shift, acc)
                            }
                            mstore(outPtr, val)
                            outPtr := add(outPtr, 32)
                            wCur := add(wCur, 9)
                            bCur := add(bCur, 4)
                        }
                    }
                }
            }

            // cfg packs: [nPixels(8b) | cIn(8b) | cOut(8b) | shift(8b)]
            function runPointwise(src, dst, wPtr, bPtr, cfg) {
                let shift := and(cfg, 0xff)
                let cOut := and(shr(8, cfg), 0xff)
                let cIn := and(shr(16, cfg), 0xff)
                let nPixels := and(shr(24, cfg), 0xff)
                let inStride := shl(5, cIn)
                let xPix := src
                let outPtr := dst

                for { let p := 0 } lt(p, nPixels) { p := add(p, 1) } {
                    let wCur := wPtr
                    let bCur := bPtr
                    for { let co := 0 } lt(co, cOut) { co := add(co, 1) } {
                        let acc := sar(224, mload(bCur))
                        let xCur := xPix
                        for { let ci := 0 } lt(ci, cIn) { ci := add(ci, 16) } {
                            acc := dot16(acc, xCur, mload(add(wCur, ci)))
                            xCur := add(xCur, 512)
                        }
                        let val := 0
                        if sgt(acc, 0) {
                            val := shr(shift, acc)
                        }
                        mstore(outPtr, val)
                        outPtr := add(outPtr, 32)
                        wCur := add(wCur, cIn)
                        bCur := add(bCur, 4)
                    }
                    xPix := add(xPix, inStride)
                }
            }

            function runPw4AndPool(src, poolDst, wPtr, bPtr, shift) {
                for { let i := 0 } lt(i, 4096) { i := add(i, 32) } {
                    mstore(add(poolDst, i), 0)
                }

                let xPix := src
                for { let p := 0 } lt(p, 16) { p := add(p, 1) } {
                    let wCur := wPtr
                    let bCur := bPtr
                    let poolPtr := poolDst
                    for { let co := 0 } lt(co, 128) { co := add(co, 1) } {
                        let acc := sar(224, mload(bCur))
                        let w0 := mload(wCur)
                        let w1 := mload(add(wCur, 32))
                        acc := dot16(acc, xPix, w0)
                        acc := dot16(acc, add(xPix, 512), shl(128, w0))
                        acc := dot16(acc, add(xPix, 1024), w1)
                        acc := dot16(acc, add(xPix, 1536), shl(128, w1))

                        if sgt(acc, 0) {
                            mstore(poolPtr, add(mload(poolPtr), shr(shift, acc)))
                        }
                        poolPtr := add(poolPtr, 32)
                        wCur := add(wCur, 64)
                        bCur := add(bCur, 4)
                    }
                    xPix := add(xPix, 2048)
                }
            }

            // Execute all 9 Conv Layers + Global Sum Pool + FC Head
            runConv1(imgMem, patchMem, bufA, add(wBase, OFF_CONV1_W), add(wBase, OFF_CONV1_B), byte(6, hdr))
            runDepthwise(bufA, bufB, patchMem, add(wBase, OFF_DW2_W), add(wBase, OFF_DW2_B), or(0x1008100200, byte(7, hdr)))
            runPointwise(bufB, bufA, add(wBase, OFF_PW2_W), add(wBase, OFF_PW2_B), or(0x40102000, byte(8, hdr)))
            runDepthwise(bufA, bufB, patchMem, add(wBase, OFF_DW2B_W), add(wBase, OFF_DW2B_B), or(0x0808200100, byte(9, hdr)))
            runPointwise(bufB, bufA, add(wBase, OFF_PW2B_W), add(wBase, OFF_PW2B_B), or(0x40202000, byte(10, hdr)))
            runDepthwise(bufA, bufB, patchMem, add(wBase, OFF_DW3_W), add(wBase, OFF_DW3_B), or(0x0804200200, byte(11, hdr)))
            runPointwise(bufB, bufA, add(wBase, OFF_PW3_W), add(wBase, OFF_PW3_B), or(0x10204000, byte(12, hdr)))
            runDepthwise(bufA, bufB, patchMem, add(wBase, OFF_DW4_W), add(wBase, OFF_DW4_B), or(0x0404400100, byte(13, hdr)))
            runPw4AndPool(bufB, bufA, add(wBase, OFF_PW4_W), add(wBase, OFF_PW4_B), byte(14, hdr))

            let fcW := add(wBase, OFF_FC_W)
            let acc := sar(224, mload(add(wBase, OFF_FC_B)))
            for { let i := 0 } lt(i, 128) { i := add(i, 16) } {
                acc := dot16(acc, add(bufA, shl(5, i)), mload(add(fcW, i)))
            }
            score := acc
        }
    }
}
