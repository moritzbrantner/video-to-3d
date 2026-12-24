/** The optional test clip. It is fetched only when the user chooses it. */
const TREVI_DEMO_URL =
  "https://upload.wikimedia.org/wikipedia/commons/a/a8/Fontaine_de_Trevi.webm";
export const TREVI_DEMO_FILE_PAGE =
  "https://commons.wikimedia.org/wiki/File:Fontaine_de_Trevi.webm";
export const TREVI_DEMO_LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/";
export const TREVI_DEMO_FILE_NAME = "trevi-fountain-demo.webm";

export async function downloadTreviDemo(): Promise<File> {
  const response = await fetch(TREVI_DEMO_URL);
  if (!response.ok) {
    throw new Error(`Trevi demo download failed with HTTP ${response.status}`);
  }
  const blob = await response.blob();
  return new File([blob], TREVI_DEMO_FILE_NAME, {
    type: blob.type || "video/webm",
    lastModified: 0,
  });
}
