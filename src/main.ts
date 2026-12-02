import './style.css';
import './engine/engine.css';
import { renderApp } from './app';
import { chapters } from './chapters';

const root = document.getElementById('app');
if (root) renderApp(root, chapters);
