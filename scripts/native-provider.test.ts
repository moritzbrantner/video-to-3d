import { expect, test } from "bun:test";
import { chooseNativeProvider } from "./studio/cameras";

test("an explicit selection overrides the parity record", async () => {
  expect(await chooseNativeProvider("rust")).toEqual({
    provider: "rust", reason: "Selected by VIDEO_TO_3D_NATIVE_PROVIDER=rust.",
  });
  expect((await chooseNativeProvider("colmap")).provider).toBe("colmap");
});

test("COLMAP stays preferred without a Rust parity record", async () => {
  expect(await chooseNativeProvider("auto", "/nonexistent/native-provider-parity.json")).toEqual({
    provider: "colmap", reason: "No Rust parity record exists yet.",
  });
});

test("an unknown selection is rejected", async () => {
  await expect(chooseNativeProvider("glomap")).rejects.toThrow("colmap, rust or auto");
});
