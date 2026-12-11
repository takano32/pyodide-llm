/**
 * Streaming export & verified import of converted OPFS model checkpoints (T932.1 / T1294).
 *
 * Modularized into:
 *   - checkpoint-transfer-format.ts : Envelope schema, SHA-256 hashing, manifest validation
 *   - checkpoint-transfer-io.ts     : Export/import streaming & memory/OPFS adapters
 *   - checkpoint-transfer-ui.ts     : Progress status formatting & DOM wiring
 */

export {
  ARCHIVE_MAGIC,
  ARCHIVE_VERSION,
  type ArchiveFileEntry,
  type CheckpointArchiveManifest,
  type CheckpointStorageAdapter,
  CheckpointTransferError,
  type CheckpointTransferErrorCode,
  type ExportOptions,
  type ExportedArchive,
  type ImportOptions,
  type ImportResult,
  type TransferProgress,
  isSafeFileName,
  parseManifest,
  sha256Hex,
} from "./checkpoint-transfer-format.ts";

export {
  createMemoryAdapter,
  createOpfsAdapter,
  exportCheckpointArchive,
  importCheckpointArchive,
} from "./checkpoint-transfer-io.ts";

export {
  formatTransferStatus,
  mountCheckpointTransferUI,
} from "./checkpoint-transfer-ui.ts";
