import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import App from '../App';
import { createSyntheticReport, runScreeningFromUi, stubSuccessfulApi } from '../test/fixtures';

describe('10,000-row library', () => {
  it('keeps the rendered DOM to a small window and still scrolls', async () => {
    const report = createSyntheticReport({ nCompounds: 10_000 });
    stubSuccessfulApi(report);
    const started = performance.now();
    render(<App />);
    await runScreeningFromUi();
    await waitFor(() => {
      expect(screen.getAllByTestId('library-row').length).toBeGreaterThan(0);
    });
    const elapsed = performance.now() - started;
    const rendered = screen.getAllByTestId('library-row');
    expect(rendered.length).toBeLessThan(40);
    expect(rendered[0]?.textContent).toContain('synthetic-row-0');

    const viewport = screen.getByTestId('library-viewport');
    fireEvent.scroll(viewport, { target: { scrollTop: 8000 } });
    await waitFor(() => {
      expect(screen.getAllByTestId('library-row')[0]?.textContent).not.toContain('synthetic-row-0');
    });
    expect(screen.getAllByTestId('library-row').length).toBeLessThan(40);
    console.log(`10,000-row synthetic fixture: ${rendered.length} DOM rows; ${elapsed.toFixed(0)} ms in jsdom`);
  }, 15_000);
});
