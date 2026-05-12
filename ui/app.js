// ===== AI INDICATORS =====
const AI_WORDS = [
  'additionally','furthermore','moreover','consequently','nevertheless',
  'significantly','importantly','specifically','particularly','essentially',
  'fundamentally','subsequently','accordingly','comprehensively',
  'it is important to note','in conclusion','in summary','firstly','secondly',
  'thirdly','in addition','on the other hand','as a result','for instance',
  'in today\'s world','plays a crucial role','it is essential',
  'delve','utilize','facilitate','implement','comprehensive',
  'leveraging','streamline','optimize','enhance','robust'
];
const HUMAN_WORDS = [
  'i think','i believe','i feel','i mean','i guess','you know',
  'like','kinda','gonna','wanna','lol','haha','omg','btw','tbh',
  'stuff','things','pretty much','sort of','kind of',
  'honestly','literally','basically','actually','anyway',
  'ok so','well','um','yeah','dont','cant','wont','im','ive'
];

function analyzeText(text) {
  if (!text || text.trim().length < 20) return null;
  const lower = text.toLowerCase();
  const words = text.split(/\s+/);
  const sentences = text.split(/[.!?]+/).filter(s => s.trim());
  const wordCount = words.length;

  let aiScore = 0, humanScore = 0;
  AI_WORDS.forEach(w => { const m = lower.match(new RegExp('\\b'+w.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')+'\\b','gi')); if(m) aiScore += m.length; });
  HUMAN_WORDS.forEach(w => { const m = lower.match(new RegExp('\\b'+w.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')+'\\b','gi')); if(m) humanScore += m.length; });

  const avgSentLen = sentences.length > 0 ? wordCount / sentences.length : 0;
  const uniqueWords = new Set(words.map(w => w.toLowerCase().replace(/[^a-z]/g,'')).filter(w => w));
  const vocabRichness = uniqueWords.size / Math.max(wordCount, 1);

  let raw = 0.5;
  raw += (aiScore / Math.max(wordCount/100,1)) * 0.08;
  raw -= (humanScore / Math.max(wordCount/100,1)) * 0.1;
  if (avgSentLen > 18) raw += 0.06;
  if (vocabRichness < 0.45) raw += 0.05;
  if (vocabRichness > 0.6) raw -= 0.05;

  const confidence = Math.max(0.05, Math.min(0.98, raw));
  const isAI = confidence > 0.5;
  const verdict = confidence > 0.7 ? (isAI ? 'AI-Generated' : 'Human-Written')
    : confidence > 0.55 ? (isAI ? 'Likely AI' : 'Likely Human') : 'Uncertain';

  return { verdict, isAI, confidence: Math.round(confidence*100), wordCount, sentenceCount: sentences.length, aiScore, humanScore };
}

// ===== SAMPLES =====
const SAMPLES = {
  ai: `Furthermore, it is important to note that the advancement of artificial intelligence has significantly transformed various aspects of our daily lives. The implementation of machine learning algorithms has facilitated the development of sophisticated systems that can comprehensively analyze complex datasets. Additionally, these technologies have the potential to enhance productivity and optimize resource allocation across multiple industries. In conclusion, the integration of AI into modern society represents a fundamental shift in how we approach problem-solving and decision-making processes.`,
  human: `honestly i think AI is pretty cool but also kinda scary sometimes?? like my friend showed me chatgpt the other day and i was literally blown away. but then i started wondering if itll take our jobs lol. i dont really know much about how it works tbh but it feels like everything is changing so fast. anyway gotta go study for my exam tomorrow`
};

// ===== INIT =====
document.addEventListener('DOMContentLoaded', () => {
  // Navigation
  const links = document.querySelectorAll('.nav-links a');
  links.forEach(l => l.addEventListener('click', e => {
    e.preventDefault();
    document.querySelector(l.getAttribute('href'))?.scrollIntoView({behavior:'smooth'});
  }));
  window.addEventListener('scroll', () => {
    const y = window.scrollY + 100;
    document.querySelectorAll('.section,.hero').forEach(sec => {
      const id = sec.id;
      if (y >= sec.offsetTop && y < sec.offsetTop + sec.offsetHeight) {
        links.forEach(l => l.classList.toggle('active', l.getAttribute('href') === '#'+id));
      }
    });
  });

  // Particles
  const pc = document.getElementById('particles');
  if (pc) for (let i = 0; i < 20; i++) {
    const p = document.createElement('div');
    p.className = 'particle';
    p.style.cssText = `left:${Math.random()*100}%;top:${Math.random()*100}%;animation-delay:${Math.random()*6}s;animation-duration:${4+Math.random()*4}s;opacity:${.1+Math.random()*.3}`;
    pc.appendChild(p);
  }

  // Accuracy bars
  const obs = new IntersectionObserver(entries => {
    entries.forEach(e => { if(e.isIntersecting){ setTimeout(()=>{ e.target.style.width = e.target.dataset.accuracy+'%'; },200); obs.unobserve(e.target); }});
  }, {threshold:.3});
  document.querySelectorAll('.acc-fill').forEach(b => obs.observe(b));

  // Scroll animations
  const obs2 = new IntersectionObserver(entries => {
    entries.forEach(e => { if(e.isIntersecting){ e.target.style.opacity='1'; e.target.style.transform='translateY(0)'; obs2.unobserve(e.target); }});
  }, {threshold:.1});
  document.querySelectorAll('.card,.team-card,.stat-box,.pipe-step').forEach(el => {
    el.style.opacity='0'; el.style.transform='translateY(15px)'; el.style.transition='opacity .5s,transform .5s';
    obs2.observe(el);
  });

  // Detector
  const input = document.getElementById('det-input');
  const charCount = document.getElementById('char-count');
  if (input) {
    input.addEventListener('input', () => {
      charCount.textContent = input.value.split(/\s+/).filter(w=>w).length + ' words';
    });
  }

  document.getElementById('sample-ai')?.addEventListener('click', () => { input.value = SAMPLES.ai; input.dispatchEvent(new Event('input')); });
  document.getElementById('sample-human')?.addEventListener('click', () => { input.value = SAMPLES.human; input.dispatchEvent(new Event('input')); });

  document.getElementById('analyze-btn')?.addEventListener('click', () => {
    const text = input.value.trim();
    if (text.length < 20) { alert('Please enter at least 20 characters.'); return; }
    const r = analyzeText(text);
    document.getElementById('empty-state').classList.add('hidden');
    const panel = document.getElementById('result-panel');
    panel.classList.remove('hidden');

    const v = document.getElementById('verdict');
    v.textContent = r.verdict;
    v.className = 'result-verdict ' + (r.isAI ? 'ai' : r.confidence > 45 ? 'uncertain' : 'human');

    const circ = 2 * Math.PI * 50;
    const ring = document.getElementById('ring-fill');
    ring.style.strokeDasharray = circ;
    ring.style.strokeDashoffset = circ - (r.confidence/100)*circ;
    ring.style.stroke = r.isAI ? '#ef4444' : '#10b981';
    document.getElementById('conf-val').textContent = r.confidence+'%';

    document.getElementById('ind-words').textContent = r.wordCount;
    document.getElementById('ind-sentences').textContent = r.sentenceCount;
    document.getElementById('ind-ai').textContent = r.aiScore;
    document.getElementById('ind-human').textContent = r.humanScore;
  });

  document.getElementById('clear-btn')?.addEventListener('click', () => {
    input.value = ''; charCount.textContent = '0 words';
    document.getElementById('result-panel').classList.add('hidden');
    document.getElementById('empty-state').classList.remove('hidden');
  });
});
