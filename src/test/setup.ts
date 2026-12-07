import '@testing-library/jest-dom';
import 'fake-indexeddb/auto';

// Minimal polyfills for jsdom environment
if (typeof URL.createObjectURL !== 'function') {
  URL.createObjectURL = () => 'blob:mock-url';
  URL.revokeObjectURL = () => undefined;
}
