// Verify a rejected upload clears an earlier dog result and a new clip resets UI.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const elements = new Map();
function element(id) {
  if (!elements.has(id)) elements.set(id, { hidden: false, textContent: '', replaceChildren() { this.textContent = ''; } });
  return elements.get(id);
}
const cards = ['arousal','valence'].map(target=>({dataset:{target}, hidden:false,
  querySelector(selector) { return element(target+selector); }}));
const app = fs.readFileSync('web_demo/app.js', 'utf8');
const clear = app.slice(app.indexOf('function clearResults('), app.indexOf('function drawWaveform('));
const display = app.slice(app.indexOf('function displayResults('), app.indexOf('fileInput.addEventListener("change"'));
const context = vm.createContext({ byId:element, cards, status:element('status'),
  document:{querySelector:()=>element('interpretation')}, breed:{selectedOptions:[{textContent:'Husky'}]} });
vm.runInContext(clear+display, context);
for(const status of ['non_dog','uncertain']) {
  element('arousal.prediction').textContent='High';
  element('arousal.scores').textContent='stale score';
  context.result={audio_check:{status,message:'Try another recording'},predictions:{}};
  vm.runInContext('displayResults(result)', context);
  assert(cards.every(c=>c.hidden));
  assert.equal(element('arousal.scores').textContent,'');
  assert.equal(element('arousal.prediction').textContent,'—');
  assert.equal(element('audio-check').hidden,false);
  vm.runInContext('clearResults("Ready")',context);
  assert(cards.every(c=>!c.hidden));
  assert.equal(element('audio-check').hidden,true);
}
context.result={predictions:{}};
assert.throws(()=>vm.runInContext('displayResults(result)',context), /dog-sound check/);
console.log('Non-dog/uncertain UI and stale-result checks passed');
