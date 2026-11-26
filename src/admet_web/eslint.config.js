import tseslint from 'typescript-eslint';

export default tseslint.config(
  { ignores: ['dist/**', 'node_modules/**', '*.js', 'vite.config.ts.timestamp-*.mjs'] },
  ...tseslint.configs.recommended,
);
