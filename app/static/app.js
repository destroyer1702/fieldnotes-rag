const $ = (selector) => document.querySelector(selector);

function element(tag, text = '', className = '') {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === 'string' ? body.detail : `Request failed (${response.status}).`);
  }
  return response.json();
}

const passages = new Map();
let previousBenchmark;

function renderHandbook(data) {
  const documents = new Map();
  for (const passage of data.passages) {
    passages.set(passage.id, passage);
    if (!documents.has(passage.document)) documents.set(passage.document, []);
    documents.get(passage.document).push(passage);
  }
  $('#corpus-summary').textContent = `${documents.size} documents · ${passages.size} passages`;
  for (const [title, sections] of documents) {
    const details = element('details');
    details.append(element('summary', title));
    for (const passage of sections) {
      const article = element('article');
      article.append(element('h3', passage.heading), element('p', passage.text));
      details.append(article);
    }
    $('#library').append(details);
  }
  if (data.generation_available) {
    $('#mode option[value="llm"]').disabled = false;
    $('#model-note').textContent = 'LLM mode sends the question and retrieved passages to the configured model.';
  } else {
    $('#model-note').textContent = 'Source excerpt works offline. LLM mode needs a configured model.';
  }
}

const handbook = api('/api/handbook').then(renderHandbook).catch(() => {
  $('#corpus-summary').textContent = 'Handbook unavailable';
});

function renderAnswer(result) {
  $('#answer').textContent = result.answer;
  const mode = result.abstained ? 'No answer' : result.mode === 'llm' ? 'LLM answer' : 'Source excerpt';
  $('#result-meta').textContent = `${mode} · ${result.latency_ms.toFixed(1)} ms`;
  for (const id of result.citations) {
    const source = passages.get(id);
    const details = element('details');
    details.append(element('summary', source ? `${source.document} · ${source.heading}` : id));
    if (source) details.append(element('p', source.text));
    $('#citations').append(details);
  }
  for (const [index, hit] of result.retrieved.entries()) {
    const row = element('div', '', 'trace-item');
    row.append(element('strong', `${index + 1}. ${passages.get(hit.id)?.heading ?? hit.id}`));
    row.append(element('span', `Score ${hit.score} · Matched ${hit.terms.join(', ')}`));
    $('#trace-rows').append(row);
  }
  $('#trace').hidden = result.retrieved.length === 0;
}

$('#ask-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const input = $('#question');
  const question = input.value.trim();
  if ($('#submit').disabled) return;
  if (!question) {
    input.setCustomValidity('Enter a question.');
    input.reportValidity();
    return;
  }
  $('#submit').disabled = true;
  $('#result').hidden = false;
  $('#answer').textContent = 'Searching the handbook…';
  $('#result-meta').textContent = '';
  $('#trace').hidden = true;
  $('#trace').open = false;
  $('#trace-rows').replaceChildren();
  $('#citations').replaceChildren();
  try {
    const result = await api('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, method: $('#method').value, generate: $('#mode').value === 'llm' }),
    });
    await handbook;
    renderAnswer(result);
  } catch (error) {
    $('#answer').textContent = error.message;
  } finally {
    $('#submit').disabled = false;
  }
});

$('#question').addEventListener('input', (event) => event.target.setCustomValidity(''));
for (const button of document.querySelectorAll('.examples button')) {
  button.addEventListener('click', () => {
    if ($('#submit').disabled) return;
    $('#question').setCustomValidity('');
    $('#question').value = button.textContent;
    $('#ask-form').requestSubmit();
  });
}

const benchmarkMetrics = [
  ['Recall@3', 'Expected sources found in the top three.', 'recall_at_3'],
  ['MRR@3', 'Rewards finding the first relevant source earlier.', 'mrr_at_3'],
  ['Abstention rate', 'Unanswerable questions the app left unanswered.', 'abstention_rate'],
];

function caseFailed(result) {
  return result.recall === null ? !result.abstained : result.recall < 1 || result.abstained;
}

function caseCell(result) {
  const cell = element('td');
  const content = element('div', '', 'case-stack');
  const label = result.recall === null
    ? (result.abstained ? 'Abstained' : 'Answered without expected evidence')
    : `${Math.round(result.recall * 100)}% recall${result.abstained ? ' · Abstained' : ''}`;
  content.append(element('span', label, `case-score${caseFailed(result) ? ' miss' : ''}`));
  for (const id of result.retrieved) {
    content.append(element('span', passages.get(id)?.heading ?? id, 'note case-note'));
  }
  cell.append(content);
  return cell;
}

function renderCases() {
  if (!previousBenchmark) return;
  const [overlap, bm25] = previousBenchmark;
  const rows = [];
  for (const [index, result] of overlap.cases.entries()) {
    const alternative = bm25.cases[index];
    if ($('#misses').checked && !caseFailed(result) && !caseFailed(alternative)) continue;
    const row = element('tr');
    const question = element('td');
    question.append(element('strong', result.question));
    const expected = result.sources.map((id) => passages.get(id)?.heading ?? id).join(' · ');
    question.append(element('span', expected || 'No answer in the handbook', 'note case-note'));
    row.append(question, caseCell(result), caseCell(alternative));
    rows.push(row);
  }
  if (rows.length === 0) {
    const row = element('tr');
    const cell = element('td', 'No missed cases.');
    cell.colSpan = 3;
    row.append(cell);
    rows.push(row);
  }
  $('#eval-cases').replaceChildren(...rows);
}

async function showBenchmark() {
  if (previousBenchmark) return;
  try {
    const [data] = await Promise.all([api('/api/evaluation'), handbook]);
    if (previousBenchmark) return;
    previousBenchmark = data.results;
    const [overlap, bm25] = data.results;
    $('#eval-note').textContent = `${bm25.answerable_count} answerable and ${bm25.unanswerable_count} unanswerable questions. Both methods use the same handbook and top-three cutoff.`;
    for (const [title, description, key] of benchmarkMetrics) {
      const metric = element('article', '', 'metric');
      const values = element('ul');
      const format = (value) => key === 'mrr_at_3' ? value.toFixed(2) : `${(value * 100).toFixed(1)}%`;
      for (const [label, data] of [['Keyword overlap', overlap], ['BM25', bm25]]) {
        const row = element('li');
        row.append(element('span', label), element('strong', format(data[key])));
        values.append(row);
      }
      metric.append(element('h3', title), element('p', description, 'note'), values);
      $('#metrics').append(metric);
    }
    renderCases();
  } catch (error) {
    $('#eval-note').textContent = error.message;
  }
}

function selectView(evaluation) {
  $('#ask-view').hidden = evaluation;
  $('#eval-view').hidden = !evaluation;
  $('#show-ask').setAttribute('aria-pressed', !evaluation);
  $('#show-eval').setAttribute('aria-pressed', evaluation);
  if (evaluation) showBenchmark();
}

$('#show-ask').addEventListener('click', () => selectView(false));
$('#show-eval').addEventListener('click', () => selectView(true));
$('#misses').addEventListener('change', renderCases);
