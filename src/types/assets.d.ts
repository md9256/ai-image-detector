declare module "*.onnx" {
  const value: number;
  export default value;
}

declare module "expo-file-system/legacy" {
  export const documentDirectory: string | null;
  export function getInfoAsync(
    fileUri: string
  ): Promise<{ exists: boolean; uri: string; size?: number }>;
  export function makeDirectoryAsync(
    fileUri: string,
    options?: { intermediates?: boolean }
  ): Promise<void>;
  export function copyAsync(options: {
    from: string;
    to: string;
  }): Promise<void>;
}

declare module "upng-js" {
  interface DecodedImage {
    width: number;
    height: number;
    depth: number;
    ctype: number;
    data: ArrayBuffer;
  }
  function decode(buffer: ArrayBuffer | Buffer): DecodedImage;
  function toRGBA8(decoded: DecodedImage): ArrayBuffer[];
  export default { decode, toRGBA8 };
}
