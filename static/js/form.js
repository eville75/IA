document.getElementById('modelo-form').addEventListener('submit', async function(e){
  e.preventDefault();
  const form = e.target;
  const resEl = document.getElementById('resultado');
  if (typeof form.reportValidity === 'function' && !form.reportValidity()) {
    resEl.className = 'resultado error';
    resEl.textContent = 'Preencha todos os campos corretamente';
    return;
  }
  resEl.className = 'resultado loading';
  resEl.textContent = 'Calculando...';
  try {
    const resp = await fetch('/predict/', {
      method: 'POST',
      body: new FormData(form),
    });
    let out;
    const ct = resp.headers.get('content-type') || '';
    if (ct.includes('application/json')) {
      out = await resp.json();
    } else {
      const txt = await resp.text();
      throw new Error(txt || 'Resposta não JSON');
    }
    if (!resp.ok) {
      resEl.className = 'resultado error';
      resEl.textContent = out.error || 'Erro ao calcular';
      return;
    }
    const formatter = new Intl.NumberFormat('pt-BR', { style: 'currency', currency: 'BRL' });
    const valor = formatter.format(out.price);
    resEl.className = 'resultado success';
    resEl.innerHTML = `<span class=\"icon\">✓</span><span>Preço estimado: <span class=\"valor\">${valor}</span></span>`;
  } catch (err) {
    resEl.className = 'resultado error';
    resEl.textContent = `Erro: ${err && err.message ? err.message : 'Erro de rede'}`;
  }
});
