(function () {
  'use strict';

  function renderMath() {
    if (typeof katex === 'undefined') return;

    // 1. Handle any <script type="math/tex"> emitted by older kramdown configs
    document.querySelectorAll('script[type^="math/tex"]').forEach(function (script) {
      var displayMode = script.type.indexOf('mode=display') !== -1;
      var container = document.createElement(displayMode ? 'div' : 'span');
      try {
        katex.render(script.textContent || '', container, {
          displayMode: displayMode,
          throwOnError: false,
          strict: false
        });
      } catch (_) {
        container.textContent = script.textContent || '';
      }
      if (script.parentNode) {
        script.parentNode.replaceChild(container, script);
      }
    });

    // 2. Render inline & display delimiters across the document
    if (typeof renderMathInElement === 'function') {
      renderMathInElement(document.body, {
        delimiters: [
          { left: '$$', right: '$$', display: true },
          { left: '\\[', right: '\\]', display: true },
          { left: '$', right: '$', display: false },
          { left: '\\(', right: '\\)', display: false }
        ],
        ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'option'],
        ignoredClasses: ['mermaid', 'no-math'],
        throwOnError: false,
        strict: false
      });
    }
  }

  function registerLeanLanguage() {
    if (typeof hljs === 'undefined') return;
    if (hljs.getLanguage('lean')) return;

    hljs.registerLanguage('lean', function () {
      var KEYWORDS = [
        'import', 'open', 'namespace', 'end', 'section', 'variable', 'universe',
        'theorem', 'lemma', 'def', 'abbrev', 'example', 'axiom', 'opaque', 'constant',
        'structure', 'inductive', 'class', 'instance', 'where', 'deriving',
        'private', 'protected', 'noncomputable', 'partial', 'unsafe', 'mutual',
        'by', 'let', 'have', 'show', 'from', 'in', 'do', 'return',
        'if', 'then', 'else', 'match', 'with', 'fun', 'forall', 'exists',
        'set_option', 'attribute', 'syntax', 'macro', 'elab', 'infix', 'prefix', 'notation',
        'calc', 'suffices', 'obtain', 'rcases', 'rintro', 'intro', 'intros',
        'exact', 'apply', 'refine', 'rw', 'rwa', 'simp', 'simpa', 'dsimp',
        'induction', 'cases', 'omega', 'decide', 'native_decide', 'rfl', 'trivial', 'constructor',
        'sorry', 'admit'
      ].join(' ');

      var BUILTINS = [
        'Prop', 'Type', 'Sort', 'Nat', 'Int', 'Bool', 'String', 'Char',
        'Float', 'List', 'Array', 'Option', 'Unit', 'Fin', 'BitVec',
        'True', 'False', 'true', 'false', 'And', 'Or', 'Not', 'Iff', 'Eq'
      ].join(' ');

      return {
        name: 'Lean',
        aliases: ['lean4'],
        keywords: {
          keyword: KEYWORDS,
          built_in: BUILTINS
        },
        contains: [
          hljs.COMMENT('--', '$'),
          hljs.COMMENT('/-', '-/', { contains: ['self'] }),
          hljs.QUOTE_STRING_MODE,
          {
            className: 'meta',
            begin: /#(?:check|eval|print|reduce|axioms_counted|guard)\b/
          },
          {
            match: [
              /\b(?:theorem|lemma|def|abbrev|structure|inductive|class|axiom)\b/,
              /\s+/,
              /[A-Za-z_][A-Za-z0-9_'.]*/
            ],
            scope: {
              1: 'keyword',
              3: 'title.function'
            }
          },
          {
            className: 'operator',
            begin: /∀|∃|→|↔|←|↦|∧|∨|¬|≤|≥|≠|∈|⊆|×|∘|:=|⟨|⟩/
          },
          {
            className: 'number',
            begin: /\b\d+(?:\.\d+)?\b/
          }
        ]
      };
    });
  }

  function highlightCodeBlocks() {
    if (typeof hljs === 'undefined') return;
    registerLeanLanguage();

    document.querySelectorAll('pre code').forEach(function (code) {
      // Skip Mermaid blocks
      if (code.classList.contains('language-mermaid') || code.closest('.language-mermaid')) {
        return;
      }
      // Skip blocks already tokenized by Jekyll/Rouge (contain span tokens)
      if (code.querySelector('span[class]')) {
        return;
      }
      // Determine language from code class or wrapping Rouge div
      var langMatch = (code.className || '').match(/language-([a-zA-Z0-9_+-]+)/);
      if (!langMatch) {
        var wrapper = code.closest('[class*="language-"]');
        if (wrapper) {
          langMatch = wrapper.className.match(/language-([a-zA-Z0-9_+-]+)/);
          if (langMatch) {
            code.classList.add('language-' + langMatch[1]);
          }
        }
      }
      try {
        hljs.highlightElement(code);
      } catch (_) {
        // Leave plain text untouched if language is unrecognized
      }
    });
  }

  function bindCopyButton(btn, getText) {
    btn.addEventListener('click', function () {
      var text = getText();
      if (!text) return;

      var markCopied = function () {
        var prev = btn.textContent;
        btn.textContent = 'Copied';
        btn.classList.add('is-copied');
        window.setTimeout(function () {
          btn.textContent = prev;
          btn.classList.remove('is-copied');
        }, 1600);
      };

      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(markCopied).catch(function () {});
      } else {
        var area = document.createElement('textarea');
        area.value = text;
        area.style.position = 'fixed';
        area.style.opacity = '0';
        document.body.appendChild(area);
        area.select();
        try {
          document.execCommand('copy');
          markCopied();
        } catch (_) {}
        document.body.removeChild(area);
      }
    });
  }

  function setupCopyButtons() {
    // 1. Buttons built into theorem cards
    document.querySelectorAll('.thm-card__code-section').forEach(function (section) {
      var btn = section.querySelector('.code-copy-btn');
      var code = section.querySelector('pre code');
      if (btn && code) {
        bindCopyButton(btn, function () { return code.textContent; });
      }
    });

    // 2. Regular post code blocks (skip Mermaid and theorem cards)
    document.querySelectorAll('.post-content pre').forEach(function (pre) {
      if (pre.closest('.thm-card') || pre.closest('.language-mermaid')) return;
      var code = pre.querySelector('code');
      if (!code || code.classList.contains('language-mermaid')) return;
      if (pre.querySelector('.code-copy-btn')) return;

      var btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'code-copy-btn code-copy-btn--floating';
      btn.textContent = 'Copy';
      btn.setAttribute('aria-label', 'Copy code');
      pre.appendChild(btn);
      bindCopyButton(btn, function () { return code.textContent; });
    });
  }

  function wrapTables() {
    document.querySelectorAll('.post-content table').forEach(function (table) {
      if (table.parentElement && table.parentElement.classList.contains('table-wrap')) return;
      var wrap = document.createElement('div');
      wrap.className = 'table-wrap';
      table.parentNode.insertBefore(wrap, table);
      wrap.appendChild(table);
    });
  }

  function initMermaidIfPresent() {
    var nodes = [];
    document.querySelectorAll('div.language-mermaid').forEach(function (wrapper) {
      var code = wrapper.querySelector('code');
      if (code) nodes.push({ target: wrapper, source: code.textContent });
    });
    document.querySelectorAll('pre > code.language-mermaid').forEach(function (code) {
      if (code.closest('div.language-mermaid')) return;
      nodes.push({ target: code.parentElement, source: code.textContent });
    });

    if (nodes.length === 0) return;

    nodes.forEach(function (item) {
      var div = document.createElement('div');
      div.className = 'mermaid';
      div.textContent = item.source;
      item.target.parentNode.replaceChild(div, item.target);
    });

    var script = document.createElement('script');
    script.src = 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js';
    script.onload = function () {
      if (typeof mermaid === 'undefined') return;
      mermaid.initialize({
        startOnLoad: false,
        theme: 'base',
        themeVariables: {
          darkMode: true,
          background: '#11141c',
          mainBkg: '#161b26',
          secondBkg: '#1b2130',
          primaryColor: '#161b26',
          primaryTextColor: '#e6ebf2',
          primaryBorderColor: '#3b4a68',
          secondaryColor: '#1b2130',
          tertiaryColor: '#11141c',
          lineColor: '#60a5fa',
          textColor: '#e6ebf2',
          edgeLabelBackground: '#11141c',
          fontFamily: '"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
          fontSize: '14px'
        }
      });
      mermaid.run();
    };
    document.head.appendChild(script);
  }

  document.addEventListener('DOMContentLoaded', function () {
    initMermaidIfPresent();
    renderMath();
    highlightCodeBlocks();
    setupCopyButtons();
    wrapTables();
  });
})();
