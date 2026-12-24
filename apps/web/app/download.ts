/** Saves a file under this name, as if the user had followed a download link. */
export function downloadFile(blob: Blob, fileName: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = fileName;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

/** The name of a video without its extension, for the files made from it. */
export function fileStem(fileName: string): string {
  return fileName.replace(/\.[^.]+$/, "");
}
