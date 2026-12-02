import './style.css';
import './engine/engine.css';
import { renderApp } from './app';
import { chapterMeta } from './chapters/manifest';

const root = document.getElementById('app');
if (root) renderApp(root, chapterMeta);
