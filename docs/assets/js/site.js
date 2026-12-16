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

  function initProofMaps() {
    document.querySelectorAll('[data-proof-map]').forEach(function (root) {
      var nodeEls = Array.prototype.slice.call(root.querySelectorAll('.pmap-node[data-node]'));
      var edgeEls = Array.prototype.slice.call(root.querySelectorAll('.pmap-edge[data-from][data-to]'));
      var detailEls = Array.prototype.slice.call(root.querySelectorAll('.pmap-detail[data-detail]'));
      if (nodeEls.length === 0) return;

      var order = nodeEls.map(function (el) { return el.getAttribute('data-node'); });
      var parents = {};
      var children = {};
      order.forEach(function (id) { parents[id] = []; children[id] = []; });

      edgeEls.forEach(function (edge) {
        var u = edge.getAttribute('data-from');
        var v = edge.getAttribute('data-to');
        if (children[u]) children[u].push(v);
        if (parents[v]) parents[v].push(u);
      });

      var stepEl = root.querySelector('[data-pmap-step]');
      var chainEl = root.querySelector('[data-pmap-chain]');
      var prevBtn = root.querySelector('[data-pmap-prev]');
      var nextBtn = root.querySelector('[data-pmap-next]');
      var allBtn = root.querySelector('[data-pmap-all]');

      var showAll = false;
      var activeId = order[0];

      function collectReachable(start, adj) {
        var seen = {};
        var queue = [start];
        seen[start] = true;
        while (queue.length > 0) {
          var cur = queue.shift();
          (adj[cur] || []).forEach(function (nxt) {
            if (!seen[nxt]) {
              seen[nxt] = true;
              queue.push(nxt);
            }
          });
        }
        return seen;
      }

      function selectNode(id, updateHash) {
        if (order.indexOf(id) === -1) id = order[0];
        activeId = id;
        var idx = order.indexOf(id);

        var ancestors = collectReachable(id, parents);
        var descendants = collectReachable(id, children);

        nodeEls.forEach(function (el) {
          var nid = el.getAttribute('data-node');
          var isSelected = nid === id;
          var isRelated = Boolean(ancestors[nid] || descendants[nid]);
          el.classList.toggle('is-selected', isSelected);
          el.classList.toggle('is-related', isRelated && !isSelected);
          el.classList.toggle('is-dimmed', !isRelated);
          el.setAttribute('aria-pressed', isSelected ? 'true' : 'false');
        });

        edgeEls.forEach(function (edge) {
          var u = edge.getAttribute('data-from');
          var v = edge.getAttribute('data-to');
          var onUpstream = Boolean(ancestors[u] && ancestors[v]);
          var onDownstream = Boolean(descendants[u] && descendants[v]);
          var isLit = onUpstream || onDownstream;
          edge.classList.toggle('is-lit', isLit);
          edge.classList.toggle('is-dimmed', !isLit);
        });

        detailEls.forEach(function (el) {
          var did = el.getAttribute('data-detail');
          el.classList.toggle('is-active', showAll || did === id);
        });

        if (stepEl) {
          var num = (idx + 1 < 10 ? '0' : '') + (idx + 1);
          stepEl.textContent = 'Milestone ' + num + ' / ' + order.length;
        }

        if (chainEl) {
          var upCount = Object.keys(ancestors).length - 1;
          var downCount = Object.keys(descendants).length - 1;
          chainEl.textContent = upCount + ' upstream · ' + downCount + ' downstream';
        }

        if (prevBtn) prevBtn.disabled = idx === 0;
        if (nextBtn) nextBtn.disabled = idx === order.length - 1;

        if (updateHash && window.history && window.history.replaceState) {
          window.history.replaceState(null, '', '#' + id);
        }
      }

      nodeEls.forEach(function (el) {
        var nid = el.getAttribute('data-node');
        el.addEventListener('click', function () {
          selectNode(nid, true);
        });
        el.addEventListener('keydown', function (ev) {
          if (ev.key === 'Enter' || ev.key === ' ') {
            ev.preventDefault();
            selectNode(nid, true);
          }
        });
      });

      if (prevBtn) {
        prevBtn.addEventListener('click', function () {
          var idx = order.indexOf(activeId);
          if (idx > 0) selectNode(order[idx - 1], true);
        });
      }

      if (nextBtn) {
        nextBtn.addEventListener('click', function () {
          var idx = order.indexOf(activeId);
          if (idx < order.length - 1) selectNode(order[idx + 1], true);
        });
      }

      if (allBtn) {
        allBtn.addEventListener('click', function () {
          showAll = !showAll;
          allBtn.setAttribute('aria-pressed', showAll ? 'true' : 'false');
          allBtn.textContent = showAll ? 'Show selected only' : 'Show all ' + order.length;
          allBtn.classList.toggle('is-active', showAll);
          selectNode(activeId, false);
        });
      }

      var initialHash = (window.location.hash || '').replace(/^#/, '');
      selectNode(order.indexOf(initialHash) !== -1 ? initialHash : order[0], false);
    });
  }

  document.addEventListener('DOMContentLoaded', function () {
    initMermaidIfPresent();
    renderMath();
    highlightCodeBlocks();
    setupCopyButtons();
    wrapTables();
    initProofMaps();
  });
})();
