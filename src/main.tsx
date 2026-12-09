import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import { runBrowserParityVerification } from './gpu/verifyWebglParity';
import './styles/tokens.css';
import './styles.css';

// Expose read-only real-browser GPU & canvas parity verification harness for automated QA
(window as unknown as Record<string, unknown>).__runClearSightBrowserVerification =
  runBrowserParityVerification;

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
