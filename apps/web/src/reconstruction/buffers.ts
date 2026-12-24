/** Turns the packed little-endian buffers of the WASM result into typed arrays. */
import type {
  DensePointBuffer,
  DenseGridSiteBuffer,
  DensePointAttributeBuffer,
  MeshTriangleBuffer,
  ReconstructionResult,
} from "./result";

type RawDensePointBuffer = {
  values_f32_le: Uint8Array;
  rgb: Uint8Array;
  length: number;
};

type RawDenseGridSiteBuffer = {
  xy_u32_le: Uint8Array;
  length: number;
};

type RawDensePointAttributeBuffer = {
  values_f32_le: Uint8Array;
  length: number;
};

type RawMeshTriangleBuffer = {
  indices_u32_le: Uint8Array;
  confidence_f32_le: Uint8Array;
  sources_u32_le?: Uint8Array;
  derived_u32_le?: Uint8Array;
  derived_barycentric_f64_le?: Uint8Array;
  length: number;
};

type RawReconstructionResult = Omit<
  ReconstructionResult,
  "dense_points" | "dense_grid_sites" | "dense_point_attributes" | "mesh_triangles"
> & {
  dense_points: RawDensePointBuffer;
  dense_grid_sites: RawDenseGridSiteBuffer;
  dense_point_attributes: RawDensePointAttributeBuffer;
  mesh_triangles: RawMeshTriangleBuffer;
};

const NATIVE_LITTLE_ENDIAN =
  new Uint8Array(new Uint32Array([0x01020304]).buffer)[0] === 0x04;

function objectRecord(value: unknown, label: string): Record<string, unknown> {
  const normalized = value instanceof Map ? Object.fromEntries(value) : value;
  if (!normalized || typeof normalized !== "object") {
    throw new Error(`camera-state contract mismatch: WASM returned invalid ${label}`);
  }
  return normalized as Record<string, unknown>;
}

function byteBuffer(value: unknown, label: string): Uint8Array {
  if (!(value instanceof Uint8Array)) {
    throw new Error(`camera-state contract mismatch: ${label} is not a Uint8Array`);
  }
  return value;
}

function packedLength(value: unknown, label: string): number {
  if (!Number.isSafeInteger(value) || (value as number) < 0) {
    throw new Error(`camera-state contract mismatch: ${label} is not a valid length`);
  }
  return value as number;
}

function float32LittleEndian(bytes: Uint8Array, label: string): Float32Array {
  if (bytes.byteLength % 4 !== 0) {
    throw new Error(`camera-state contract mismatch: ${label} byte length is not divisible by 4`);
  }
  if (NATIVE_LITTLE_ENDIAN) {
    const aligned = bytes.byteOffset % 4 === 0 ? bytes : bytes.slice();
    return new Float32Array(
      aligned.buffer,
      aligned.byteOffset,
      aligned.byteLength / Float32Array.BYTES_PER_ELEMENT,
    );
  }
  const source = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const values = new Float32Array(bytes.byteLength / 4);
  for (let index = 0; index < values.length; index += 1) {
    values[index] = source.getFloat32(index * 4, true);
  }
  return values;
}

function uint32LittleEndian(bytes: Uint8Array, label: string): Uint32Array {
  if (bytes.byteLength % 4 !== 0) {
    throw new Error(`camera-state contract mismatch: ${label} byte length is not divisible by 4`);
  }
  if (NATIVE_LITTLE_ENDIAN) {
    const aligned = bytes.byteOffset % 4 === 0 ? bytes : bytes.slice();
    return new Uint32Array(
      aligned.buffer,
      aligned.byteOffset,
      aligned.byteLength / Uint32Array.BYTES_PER_ELEMENT,
    );
  }
  const source = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const values = new Uint32Array(bytes.byteLength / 4);
  for (let index = 0; index < values.length; index += 1) {
    values[index] = source.getUint32(index * 4, true);
  }
  return values;
}

function normalizeDensePointBuffer(value: unknown): DensePointBuffer {
  const raw = objectRecord(value, "dense-point buffer") as RawDensePointBuffer;
  const length = packedLength(raw.length, "dense-point count");
  const values = float32LittleEndian(
    byteBuffer(raw.values_f32_le, "dense-point float buffer"),
    "dense-point float buffer",
  );
  const rgb = byteBuffer(raw.rgb, "dense-point RGB buffer");
  if (values.length !== length * 4 || rgb.length !== length * 3) {
    throw new Error("camera-state contract mismatch: dense-point buffer lengths are inconsistent");
  }
  return { values, rgb, length };
}

function normalizeDenseGridSiteBuffer(value: unknown): DenseGridSiteBuffer {
  const raw = objectRecord(value, "dense-grid-site buffer") as RawDenseGridSiteBuffer;
  const length = packedLength(raw.length, "dense-grid-site count");
  const xy = uint32LittleEndian(
    byteBuffer(raw.xy_u32_le, "dense-grid-site coordinate buffer"),
    "dense-grid-site coordinate buffer",
  );
  if (xy.length !== length * 2) {
    throw new Error("camera-state contract mismatch: dense-grid-site buffer lengths are inconsistent");
  }
  return { xy, length };
}

function normalizeDensePointAttributeBuffer(value: unknown): DensePointAttributeBuffer {
  const raw = objectRecord(value, "dense-point attribute buffer") as RawDensePointAttributeBuffer;
  const length = packedLength(raw.length, "dense-point attribute count");
  const values = float32LittleEndian(
    byteBuffer(raw.values_f32_le, "dense-point attribute buffer"),
    "dense-point attribute buffer",
  );
  if (values.length !== length * 2) {
    throw new Error("camera-state contract mismatch: dense-point attribute buffer lengths are inconsistent");
  }
  return { values, length };
}

function normalizeMeshTriangleBuffer(value: unknown): MeshTriangleBuffer {
  const raw = objectRecord(value, "mesh-triangle buffer") as RawMeshTriangleBuffer;
  const length = packedLength(raw.length, "mesh-triangle count");
  const indices = uint32LittleEndian(
    byteBuffer(raw.indices_u32_le, "mesh-triangle index buffer"),
    "mesh-triangle index buffer",
  );
  const confidence = float32LittleEndian(
    byteBuffer(raw.confidence_f32_le, "mesh-triangle confidence buffer"),
    "mesh-triangle confidence buffer",
  );
  const sources =
    raw.sources_u32_le === undefined
      ? new Uint32Array(0)
      : uint32LittleEndian(
          byteBuffer(raw.sources_u32_le, "mesh-triangle source buffer"),
          "mesh-triangle source buffer",
        );
  const derived =
    raw.derived_u32_le === undefined
      ? new Uint32Array(0)
      : uint32LittleEndian(
          byteBuffer(raw.derived_u32_le, "mesh derived-vertex buffer"),
          "mesh derived-vertex buffer",
        );
  const derivedBarycentric =
    raw.derived_barycentric_f64_le === undefined
      ? new Uint8Array(0)
      : byteBuffer(raw.derived_barycentric_f64_le, "mesh derived-barycentric buffer");
  if (
    indices.length !== length * 3 ||
    confidence.length !== length ||
    sources.length % 4 !== 0 ||
    derived.length % 5 !== 0 ||
    derivedBarycentric.byteLength !== (derived.length / 5) * 3 * 8
  ) {
    throw new Error("camera-state contract mismatch: mesh-triangle buffer lengths are inconsistent");
  }
  return {
    indices,
    confidence,
    sources,
    derived,
    derived_barycentric_bytes: derivedBarycentric,
    length,
  };
}

export function normalizeWasmReconstruction(value: unknown): ReconstructionResult {
  const normalized = objectRecord(value, "reconstruction") as RawReconstructionResult;
  return {
    ...normalized,
    dense_points: normalizeDensePointBuffer(normalized.dense_points),
    dense_grid_sites: normalizeDenseGridSiteBuffer(normalized.dense_grid_sites),
    dense_point_attributes: normalizeDensePointAttributeBuffer(normalized.dense_point_attributes),
    mesh_triangles: normalizeMeshTriangleBuffer(normalized.mesh_triangles),
  };
}
