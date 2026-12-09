const form = document.getElementById('transaction-form');
const result = document.getElementById('result-content');
const button = document.getElementById('analyze-button');
const sampleButton = document.getElementById('sample-button');
const timestampInput = document.getElementById('timestamp');
const weekendCheckbox = document.getElementById('weekend');
const nightCheckbox = document.getElementById('night');

function syncTimeFlags() {
  const parsed = new Date(timestampInput.value);
  if (Number.isNaN(parsed.getTime())) return;
  const day = parsed.getDay();
  const hour = parsed.getHours();
  weekendCheckbox.checked = day === 0 || day === 6;
  // Matches dataset convention where Is_Night_Transaction is 1 for hours 00:00-04:59.
  nightCheckbox.checked = hour >= 0 && hour <= 4;
}

timestampInput.addEventListener('change', syncTimeFlags);

sampleButton.addEventListener('click', () => {
  timestampInput.value = '2025-03-25T09:19';
  document.getElementById('amount').value = '500';
  document.getElementById('merchant-category').value = 'Groceries';
  document.getElementById('device-type').value = 'Android';
  document.getElementById('distance').value = '0.75';
  document.getElementById('average-spending').value = '100';
  syncTimeFlags();
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  button.disabled = true;
  button.innerHTML = 'Analyzing…';
  result.innerHTML = '<div class="empty-state"><div class="signal-icon"><span></span></div><h3>Analyzing transaction</h3><p>Sending features to the Random Forest model.</p></div>';
  const payload = {
    timestamp: document.getElementById('timestamp').value,
    amount: document.getElementById('amount').value,
    merchant_category: document.getElementById('merchant-category').value,
    device_type: document.getElementById('device-type').value,
    distance_from_home: document.getElementById('distance').value,
    avg_spending_habit: document.getElementById('average-spending').value,
    is_weekend: document.getElementById('weekend').checked,
    is_night_transaction: document.getElementById('night').checked
  };
  try {
    const response = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Prediction failed.');
    const suspicious = data.prediction === 'Suspicious';
    const confidence = Number(suspicious ? data.fraud_probability : data.normal_probability);
    const normalProb = Number(data.normal_probability);
    const fraudProb = Number(data.fraud_probability);

    const wrapper = document.createElement('div');
    wrapper.style.cssText = 'text-align:center;margin:auto;width:100%;max-width:300px';

    const badge = document.createElement('span');
    badge.className = `result-badge ${suspicious ? 'suspicious' : 'normal'}`;
    badge.textContent = suspicious ? 'REVIEW SIGNAL' : 'LOWER RISK SIGNAL';

    const title = document.createElement('h3');
    title.className = 'result-title';
    title.textContent = `${data.prediction} transaction`;

    const number = document.createElement('div');
    number.className = 'result-number';
    number.textContent = confidence.toFixed(2);
    const pct = document.createElement('span');
    pct.style.fontSize = '22px';
    pct.textContent = '%';
    number.appendChild(pct);

    const copy = document.createElement('p');
    copy.className = 'result-copy';
    copy.textContent = 'Model probability for the predicted class';

    function makeProbRow(labelText, probValue) {
      const row = document.createElement('div');
      row.className = 'probability-row';
      const label = document.createElement('span');
      label.textContent = labelText;
      const strong = document.createElement('strong');
      strong.textContent = `${probValue.toFixed(2)}%`;
      row.append(label, strong);

      const bar = document.createElement('div');
      bar.className = 'bar';
      const fill = document.createElement('span');
      fill.style.width = `${Math.max(0, Math.min(100, probValue))}%`;
      bar.appendChild(fill);
      return [row, bar];
    }

    const disclaimer = document.createElement('p');
    disclaimer.className = 'disclaimer';
    disclaimer.textContent = String(data.disclaimer || '');

    wrapper.append(
      badge,
      title,
      number,
      copy,
      ...makeProbRow('Normal', normalProb),
      ...makeProbRow('Suspicious', fraudProb),
      disclaimer
    );
    result.replaceChildren(wrapper);
  } catch (error) {
    const errorBox = document.createElement('div');
    errorBox.className = 'error-message';
    errorBox.textContent = error.message;
    result.replaceChildren(errorBox);
  } finally {
    button.disabled = false;
    button.innerHTML = 'Analyze transaction <span>→</span>';
  }
});
