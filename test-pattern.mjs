const quantization = 'Q4_K_XL';
const escapedQuant = quantization.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const quantizationPattern = new RegExp(`[-_](?:UD[-_])?${escapedQuant}(?:[-_]\\d{5}[-_]of[-_]\\d{5})?\\.(gguf|GGUF)$`, 'i');

console.log('Pattern:', quantizationPattern.toString());

const testFiles = [
  'UD-Q4_K_XL/MiniMax-M2-UD-Q4_K_XL-00001-of-00003.gguf',
  'UD-Q4_K_XL/MiniMax-M2-UD-Q4_K_XL-00002-of-00003.gguf',
  'UD-Q4_K_XL/MiniMax-M2-UD-Q4_K_XL-00003-of-00003.gguf',
  'MiniMax-M2-UD-Q4_K_XL-00001-of-00003.gguf'
];

console.log('\nTesting files:');
testFiles.forEach(file => {
  const matches = quantizationPattern.test(file);
  console.log(`  ${file}: ${matches ? '✓ MATCH' : '✗ NO MATCH'}`);
});
