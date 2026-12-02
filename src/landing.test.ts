import { describe, expect, it } from 'vitest';
import { renderLanding } from './landing';

describe('renderLanding', () => {
  it('renders the heading and a status note', () => {
    const root = document.createElement('div');
    renderLanding(root);
    expect(root.querySelector('h1')?.textContent).toContain('Transformer');
    expect(root.querySelector('.status')).not.toBeNull();
  });
});
