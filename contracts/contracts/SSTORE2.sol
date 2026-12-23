// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

/// @title SSTORE2 (Monad 128 KB-compatible)
/// @notice Stores arbitrary byte blobs as immutable contract bytecode prefixed with `0x00` (STOP).
///         Uses PUSH3 creation code so blobs up to Monad's full 128 KB contract limit work cleanly.
library SSTORE2 {
    error DeploymentFailed();
    error InvalidBlobLength();

    /// @notice Deploy `data` as a read-only bytecode contract and return its pointer address.
    function write(bytes memory data) internal returns (address pointer) {
        uint256 len = data.length;
        // Max runtime size = len + 1 (STOP prefix). 0xFFFFFF supports up to 16 MB (Monad limit is 128 KB).
        if (len == 0 || len > 0xFFFFFE) revert InvalidBlobLength();

        uint256 runtimeSize = len + 1;
        assembly {
            // Creation code (11 bytes) + STOP (1 byte) + data (len bytes):
            // 62 <uint24 runtimeSize>  PUSH3 runtimeSize
            // 80                       DUP1
            // 60 0b                    PUSH1 11 (creation code size)
            // 3d                       RETURNDATASIZE (0)
            // 39                       CODECOPY(0, 11, runtimeSize)
            // 3d                       RETURNDATASIZE (0)
            // f3                       RETURN(0, runtimeSize)
            // 00                       STOP (runtime byte 0)
            let initCode := mload(0x40)
            // Pack the 12-byte header right-aligned in the first 32 bytes, starting at initCode + 20
            let header := or(
                shl(64, or(0x62000000, runtimeSize)),
                0x80600b3d393df300
            )
            mstore(initCode, header)
            // Copy payload bytes right after the 12-byte header (at initCode + 32)
            mcopy(add(initCode, 32), add(data, 32), len)
            // Deploy from initCode + 20, total creation size = 12 + len
            pointer := create(0, add(initCode, 20), add(len, 12))
            if iszero(pointer) {
                mstore(0x00, 0x30116425) // DeploymentFailed()
                revert(0x1c, 0x04)
            }
        }
    }

    /// @notice Copy `size` bytes from an SSTORE2 pointer (skipping the leading STOP byte) into `dest`.
    function copyToMemory(address pointer, uint256 dest, uint256 offset, uint256 size) internal view {
        assembly {
            extcodecopy(pointer, dest, add(offset, 1), size)
        }
    }
}

/// @title WeightsDeployer
/// @notice Helper contract to deploy an SSTORE2 weights blob in a single transaction from Hardhat/scripts.
contract WeightsDeployer {
    event WeightsDeployed(address indexed pointer, uint256 size);

    function deploy(bytes calldata data) external returns (address pointer) {
        bytes memory mem = data;
        pointer = SSTORE2.write(mem);
        emit WeightsDeployed(pointer, data.length);
    }
}
