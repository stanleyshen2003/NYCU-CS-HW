require('@testing-library/jest-dom');

// Mock Next.js router
jest.mock('next/router', () => ({
  useRouter: () => ({
    push: jest.fn(),
    pathname: '/',
    query: {},
    asPath: '/'
  })
}));

// Mock Next.js Link
jest.mock('next/link', () => {
  return ({ children, href }) => {
    return require('react').createElement('a', { href }, children);
  };
});
