import { gguf } from '@huggingface/gguf';

const url = 'https://huggingface.co/unsloth/GLM-4.6-GGUF/resolve/main/GLM-4.6-UD-TQ1_0.gguf';

console.log('Fetching GGUF metadata from:', url);
console.log('This may take a moment...\n');

try {
  const parsed = await gguf(url, {
    allowLocalFile: false,
  });

  console.log('=== General Architecture ===');
  console.log('Architecture:', parsed.metadata['general.architecture']);
  console.log('Name:', parsed.metadata['general.name']);
  console.log('');

  console.log('=== All Metadata Keys ===');
  const allKeys = Object.keys(parsed.metadata).sort();

  // Get the architecture prefix
  const arch = parsed.metadata['general.architecture'];
  console.log(`\nKeys for architecture "${arch}":`);

  const archKeys = allKeys.filter(k => k.startsWith(`${arch}.`));
  archKeys.forEach(key => {
    const value = parsed.metadata[key];
    console.log(`  ${key}: ${JSON.stringify(value)}`);
  });

  console.log('\n=== Relevant Keys for Parameter Calculation ===');
  const relevantPatterns = ['block', 'layer', 'embedding', 'attention', 'head', 'feed_forward', 'vocab', 'intermediate'];
  const relevantKeys = allKeys.filter(k =>
    relevantPatterns.some(pattern => k.toLowerCase().includes(pattern))
  );

  relevantKeys.forEach(key => {
    const value = parsed.metadata[key];
    console.log(`  ${key}: ${JSON.stringify(value)}`);
  });

} catch (error) {
  console.error('Error fetching GGUF metadata:', error.message);
  process.exit(1);
}
