/**
 * Streaming export & verified import of converted OPFS model checkpoints (T932.1 / T1294).
 *
 * Modularized into:
 *   - checkpoint-transfer-format.ts : Envelope schema, SHA-256 hashing, manifest validation
 *   - checkpoint-transfer-io.ts     : Export/import streaming & memory/OPFS adapters
 *   - checkpoint-transfer-ui.ts     : Progress status formatting & DOM wiring
 */

import {
  ARCHIVE_MAGIC,
  ARCHIVE_VERSION,
  CheckpointTransferError,
  isSafeFileName,
  parseManifest,
  sha256Hex,
} from "./checkpoint-transfer-format.ts";
import type {
  ArchiveFileEntry,
  CheckpointArchiveManifest,
  CheckpointStorageAdapter,
  CheckpointTransferErrorCode,
  ExportOptions,
  ExportedArchive,
  ImportOptions,
  ImportResult,
  TransferProgress,
} from "./checkpoint-transfer-format.ts";
import {
  createMemoryAdapter,
  createOpfsAdapter,
  exportCheckpointArchive,
  importCheckpointArchive,
} from "./checkpoint-transfer-io.ts";
import {
  formatTransferStatus,
  mountCheckpointTransferUI,
} from "./checkpoint-transfer-ui.ts";

export {
  ARCHIVE_MAGIC,
  ARCHIVE_VERSION,
  CheckpointTransferError,
  isSafeFileName,
  parseManifest,
  sha256Hex,
  createMemoryAdapter,
  createOpfsAdapter,
  exportCheckpointArchive,
  importCheckpointArchive,
  formatTransferStatus,
  mountCheckpointTransferUI,
};
export type {
  ArchiveFileEntry,
  CheckpointArchiveManifest,
  CheckpointStorageAdapter,
  CheckpointTransferErrorCode,
  ExportOptions,
  ExportedArchive,
  ImportOptions,
  ImportResult,
  TransferProgress,
};
