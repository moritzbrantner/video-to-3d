import { expect, test } from "bun:test";
import { inferenceRecord } from "./provider-benchmark";

test("reads the learned provider and its cost from the last inference record", () => {
  const stderr = [
    "loading weights",
    '{"model": "facebook/map-anything-apache", "profile": "int8", "inference_seconds": 8.3, "peak_reserved_bytes": 4194304000}',
    "",
  ].join("\n");
  expect(inferenceRecord(stderr)).toEqual({
    provider: "facebook/map-anything-apache (int8)",
    cost: { inference_seconds: 8.3, peak_device_mib: 4000 },
  });
});

test("fails when the learned run wrote no record", () => {
  expect(() => inferenceRecord("Traceback")).toThrow("no inference record");
});
