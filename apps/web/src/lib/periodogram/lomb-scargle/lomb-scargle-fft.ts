/** Independent mixed-radix inverse DFT, unnormalized (NumPy norm="forward"). */
export function inverseFourier(real: Float64Array, imaginary: Float64Array): void {
  const length = real.length;
  const inputReal = real.slice(),
    inputImaginary = imaginary.slice();
  const scratchReal = new Float64Array(length),
    scratchImaginary = new Float64Array(length);
  const cosine = Float64Array.from({ length }, (_, i) => Math.cos((2 * Math.PI * i) / length));
  const sine = Float64Array.from({ length }, (_, i) => Math.sin((2 * Math.PI * i) / length));
  function transform(offset: number, stride: number, start: number, size: number): void {
    if (size === 1) {
      real[start] = inputReal[offset];
      imaginary[start] = inputImaginary[offset];
      return;
    }
    const radix = size % 2 === 0 ? 2 : 3;
    if (size % radix) throw new Error("LS Fourier grid must have only factors 2 and 3.");
    const block = size / radix;
    for (let j = 0; j < radix; j++)
      transform(offset + j * stride, stride * radix, start + j * block, block);
    for (let k = 0; k < size; k++) {
      let re = 0,
        im = 0;
      for (let j = 0; j < radix; j++) {
        const source = start + j * block + (k % block);
        const angle = (j * k * (length / size)) % length;
        re += real[source] * cosine[angle] - imaginary[source] * sine[angle];
        im += real[source] * sine[angle] + imaginary[source] * cosine[angle];
      }
      scratchReal[start + k] = re;
      scratchImaginary[start + k] = im;
    }
    real.set(scratchReal.subarray(start, start + size), start);
    imaginary.set(scratchImaginary.subarray(start, start + size), start);
  }
  transform(0, 1, 0, length);
}
