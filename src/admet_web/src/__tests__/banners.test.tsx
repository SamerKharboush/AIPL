import { render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import App from '../App';
import { StatusBanners } from '../components/Dashboard';
import {
  SYNTHETIC_BENCHMARK_BANNER,
  SYNTHETIC_RESEARCH_BANNER,
  createSyntheticReport,
  runScreeningFromUi,
  stubSuccessfulApi,
} from '../test/fixtures';

describe('non-removable report statements', () => {
  it('renders every API banner and exposes no control that can remove one', () => {
    render(<StatusBanners banners={[SYNTHETIC_RESEARCH_BANNER, SYNTHETIC_BENCHMARK_BANNER]} />);
    expect(screen.getByText(SYNTHETIC_RESEARCH_BANNER)).toBeTruthy();
    expect(screen.getByText(SYNTHETIC_BENCHMARK_BANNER)).toBeTruthy();
    expect(screen.queryByRole('button')).toBeNull();
    expect(screen.queryByRole('checkbox')).toBeNull();
  });

  it('shows both statements from the report in the dashboard', async () => {
    stubSuccessfulApi(createSyntheticReport());
    render(<App />);
    await runScreeningFromUi();
    await waitFor(() => {
      expect(screen.getByTestId('report-statements')).toBeTruthy();
    });
    expect(screen.getByText(SYNTHETIC_RESEARCH_BANNER)).toBeTruthy();
    expect(screen.getByText(SYNTHETIC_BENCHMARK_BANNER)).toBeTruthy();
  });
});
