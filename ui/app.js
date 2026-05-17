// ===== MODEL DEFINITIONS =====
const MODELS = {
  svm: {
    name: 'Linear SVM',
    feature: 'TF-IDF',
    accuracy: '99.75%',
    badge: '⚡ Linear SVM — TF-IDF',
    sig1: 'AI signals',
    sig2: 'Human signals',
    analyze: analyzeSVM
  },
  xgb: {
    name: 'XGBoost',
    feature: 'GloVe',
    accuracy: '96.91%',
    badge: '🌲 XGBoost — GloVe',
    sig1: 'Structural score',
    sig2: 'Lexical diversity %',
    analyze: analyzeXGB
  },
  nn: {
    name: 'Neural Network',
    feature: 'DistilBERT',
    accuracy: '99.16%',
    badge: '🧠 Neural Network — DistilBERT',
    sig1: 'Coherence score',
    sig2: 'Natural markers',
    analyze: analyzeNN
  }
};

let selectedModel = 'svm';

// ===== MODEL 1: SVM — TF-IDF heuristic =====

// Exact phrase / word matches (high-weight AI indicators from TF-IDF coefficients)
const AI_PHRASES = [
  'it is important to note', 'it is worth noting', 'it should be noted',
  'in conclusion', 'in summary', 'to summarize', 'to conclude',
  'plays a crucial role', 'plays a vital role', 'plays an important role',
  'in today\'s world', 'in today\'s society', 'in modern society',
  'a wide range of', 'a variety of',
  'in the realm of', 'in the context of', 'in terms of',
  'it is clear that', 'it is evident that',
  'this demonstrates', 'this suggests that', 'this indicates that',
  'needless to say', 'it goes without saying',
  'on the other hand', 'as a result', 'for instance', 'for example',
  'first and foremost', 'last but not least',
];

const AI_WORDS = [
  // Transitional / discourse markers
  'additionally','furthermore','moreover','consequently','nevertheless',
  'subsequently','accordingly','therefore','thus','hence','thereby',
  'firstly','secondly','thirdly','finally','ultimately','overall',
  // Formal adjectives AI overuses
  'significant','crucial','vital','pivotal','paramount','imperative',
  'essential','fundamental','comprehensive','notable','remarkable',
  'transformative','unprecedented','innovative','sophisticated',
  'intricate','multifaceted','nuanced','holistic',
  // Formal adverbs
  'significantly','importantly','specifically','particularly','essentially',
  'fundamentally','comprehensively','effectively','efficiently','notably',
  // Verbs AI overuses (base form — prefix matching handles inflections)
  'delve','utilize','facilitate','leverage','optimize','enhance',
  'streamline','foster','underscore','demonstrate','illustrate',
  'implement','navigate','prioritize','maximize','minimize',
  // Nouns AI favors
  'paradigm','framework','ecosystem','landscape','infrastructure',
  'synergy','methodology','perspective','endeavor','realm',
];

// Prefixes for catching word families: implement→implementation, utilize→utilizing, etc.
const AI_PREFIXES = [
  'utiliz', 'facilitat', 'leverag', 'optimiz', 'streamlin',
  'implement', 'demonstrat', 'prioritiz', 'maximiz', 'minimiz',
  'navigat', 'undersco',
];

// Exact human signals — contractions and first-person (strong indicators)
const HUMAN_CONTRACTIONS = [
  "i'm", "i've", "i'll", "i'd", "don't", "can't", "won't", "isn't",
  "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't",
  "doesn't", "didn't", "wouldn't", "couldn't", "shouldn't",
  "it's", "that's", "there's", "what's", "here's", "who's",
  "they're", "we're", "you're", "he's", "she's",
  "they've", "we've", "you've", "they'll", "we'll", "you'll",
  "they'd", "we'd", "you'd",
];

const HUMAN_WORDS = [
  // First-person expressions
  'i think', 'i believe', 'i feel', 'i mean', 'i guess', 'i know',
  'i found', 'i noticed', 'i realized', 'i wanted', 'i tried',
  'in my opinion', 'personally', 'from my experience', 'for me',
  // Casual / spoken language
  'you know', 'kinda', 'gonna', 'wanna', 'gotta', 'sorta',
  'lol', 'haha', 'omg', 'btw', 'tbh', 'ngl', 'imo', 'irl',
  'honestly', 'literally', 'basically', 'actually', 'anyway',
  'pretty much', 'sort of', 'kind of', 'a lot',
  'stuff', 'things', 'something like', 'whatever',
  'ok so', 'so yeah', 'yeah', 'nope', 'yep',
];

function analyzeSVM(text) {
  const lower = text.toLowerCase();
  const words = text.trim().split(/\s+/);
  const sentences = text.split(/[.!?]+/).filter(s => s.trim());
  const wordCount = words.length;

  let aiScore = 0;

  // 1. Exact phrase matches (weighted more — phrases are stronger signals)
  AI_PHRASES.forEach(phrase => {
    const escaped = phrase.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const m = lower.match(new RegExp(escaped, 'g'));
    if (m) aiScore += m.length * 2; // phrases count double
  });

  // 2. Exact word matches
  AI_WORDS.forEach(w => {
    const escaped = w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const m = lower.match(new RegExp('\\b' + escaped + '\\b', 'g'));
    if (m) aiScore += m.length;
  });

  // 3. Prefix matching for word families (implement→implementation, etc.)
  const allWords = lower.match(/\b[a-z]+\b/g) || [];
  allWords.forEach(w => {
    if (AI_PREFIXES.some(p => w.startsWith(p) && w.length > p.length)) aiScore += 1;
  });

  let humanScore = 0;

  // 4. Contraction count (strong human signal — AI almost never uses them)
  HUMAN_CONTRACTIONS.forEach(c => {
    const m = lower.match(new RegExp(c.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'g'));
    if (m) humanScore += m.length * 2; // contractions are strong signals
  });

  // 5. Casual/informal phrase matches
  HUMAN_WORDS.forEach(w => {
    const escaped = w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const m = lower.match(new RegExp('\\b' + escaped + '\\b', 'g'));
    if (m) humanScore += m.length;
  });

  // 6. First-person singular "I" (standalone — human writes about themselves)
  const iCount = (lower.match(/\bi\b/g) || []).length;
  humanScore += iCount;

  // 7. Questions and exclamations — more common in human text
  const informalPunct = (text.match(/[?!]/g) || []).length;
  if (informalPunct > 0) humanScore += informalPunct;

  // 8. Sentence length: AI prefers long, uniform sentences
  const avgSentLen = sentences.length > 0 ? wordCount / sentences.length : 0;

  // 9. Vocabulary richness per 100 words (AI text can be less diverse due to repetition)
  const uniqueWords = new Set(allWords);
  const vocabRichness = uniqueWords.size / Math.max(wordCount, 1);

  // --- Score calculation ---
  // Normalize both scores per 100 words to make it length-independent
  const aiRate   = aiScore   / wordCount * 100;
  const humRate  = humanScore / wordCount * 100;

  let raw = 0.5;
  raw += aiRate  * 0.022;   // each AI point per 100 words → +2.2%
  raw -= humRate * 0.025;   // each human point per 100 words → -2.5%
  if (avgSentLen > 22) raw += 0.07;
  else if (avgSentLen > 17) raw += 0.03;
  if (vocabRichness < 0.40) raw += 0.04;
  if (vocabRichness > 0.65) raw -= 0.04;

  const confidence = Math.max(0.04, Math.min(0.97, raw));
  return {
    confidence,
    wordCount,
    sentenceCount: sentences.length,
    sig1: aiScore,
    sig2: humanScore
  };
}

// ===== MODEL 2: XGBoost — GloVe heuristic =====
// Simulates structural/semantic patterns: sentence uniformity, punctuation
// patterns, and lexical diversity — what GloVe mean-pooling captures.
function analyzeXGB(text) {
  const words = text.trim().split(/\s+/);
  const sentences = text.split(/[.!?]+/).filter(s => s.trim());
  const wordCount = words.length;
  const lower = text.toLowerCase();

  // --- Sentence length statistics ---
  const sentLengths = sentences.map(s => s.trim().split(/\s+/).filter(w => w).length);
  const avgLen = sentLengths.reduce((a, b) => a + b, 0) / Math.max(sentLengths.length, 1);
  // Variance: AI has uniform sentence lengths, human is more erratic
  const variance = sentLengths.reduce((a, b) => a + Math.pow(b - avgLen, 2), 0) / Math.max(sentLengths.length, 1);

  // --- Lexical diversity (type-token ratio) ---
  const allWords = lower.match(/\b[a-z]+\b/g) || [];
  const uniqueWords = new Set(allWords);
  const ttr = uniqueWords.size / Math.max(allWords.length, 1); // 0–1

  // --- Punctuation density ---
  const commas = (text.match(/,/g) || []).length;
  const commaPer100 = commas / Math.max(wordCount, 1) * 100;

  // --- Semicolons (AI uses them, humans rarely do) ---
  const semicolons = (text.match(/;/g) || []).length;

  // --- Paragraph uniformity ---
  const paragraphs = text.split(/\n\s*\n/).filter(p => p.trim());
  let paraUniformity = 0;
  if (paragraphs.length > 1) {
    const paraLens = paragraphs.map(p => p.trim().split(/\s+/).length);
    const paraAvg = paraLens.reduce((a, b) => a + b, 0) / paraLens.length;
    const paraVar = paraLens.reduce((a, b) => a + Math.pow(b - paraAvg, 2), 0) / paraLens.length;
    paraUniformity = Math.max(0, 1 - paraVar / (paraAvg * paraAvg + 1));
  }

  // --- Sentence-start patterns (AI often starts with "The", "This", "In", "It") ---
  const formalStarters = /^(the |this |these |it |in |such |therefore |thus |furthermore |additionally |moreover )/i;
  const formalStartCount = sentences.filter(s => formalStarters.test(s.trim())).length;
  const formalStartRatio = formalStartCount / Math.max(sentences.length, 1);

  // --- Contractions (strong human signal) ---
  const contractionCount = (lower.match(/\b\w+n't\b|\bi'm\b|\bi've\b|\bi'll\b|\bdon't\b|\bcan't\b|\bwon't\b|\bit's\b|\bthat's\b|\bthere's\b|\bthey're\b|\bwe're\b|\byou're\b/g) || []).length;

  // --- Structural score (for display) ---
  const structuralScore = Math.round(avgLen * 0.5 + formalStartRatio * 5 + semicolons);

  // --- Score calculation ---
  let raw = 0.5;
  // Long, uniform sentences → AI
  if (avgLen > 22) raw += 0.10;
  else if (avgLen > 17) raw += 0.05;
  // Low variance → AI (uniform sentence lengths)
  if (variance < 10) raw += 0.08;
  else if (variance < 25) raw += 0.03;
  // High comma density → AI (list-heavy writing)
  if (commaPer100 > 4) raw += 0.06;
  // Semicolons → AI
  raw += Math.min(semicolons * 0.04, 0.08);
  // Formal sentence starts → AI
  raw += formalStartRatio * 0.12;
  // Paragraph uniformity → AI
  raw += paraUniformity * 0.08;
  // High TTR → more human (diverse vocabulary)
  if (ttr > 0.65) raw -= 0.08;
  else if (ttr < 0.40) raw += 0.04;
  // Contractions → human
  raw -= contractionCount * 0.04;

  const confidence = Math.max(0.04, Math.min(0.97, raw));
  return {
    confidence,
    wordCount,
    sentenceCount: sentences.length,
    sig1: structuralScore,
    sig2: Math.round(ttr * 100)
  };
}

// ===== MODEL 3: Neural Network — DistilBERT heuristic =====
// Simulates contextual embedding patterns: discourse coherence, absence
// of disfluencies, and formal argument structure — what CLS token captures.
function analyzeNN(text) {
  const lower = text.toLowerCase();
  const words = text.trim().split(/\s+/);
  const sentences = text.split(/[.!?]+/).filter(s => s.trim());
  const wordCount = words.length;

  // --- Discourse coherence markers (AI text is highly structured) ---
  const coherenceMarkers = [
    'therefore','thus','hence','consequently','as a result',
    'in conclusion','to summarize','in summary','overall','ultimately',
    'it is worth noting','it should be noted','notably','in particular',
    'building on','with respect to','in terms of','in the context of',
    'it is clear','it is evident','this demonstrates','this suggests',
    'first','second','third','finally','additionally','furthermore','moreover',
    'however','although','despite','nevertheless','on the other hand',
  ];
  let coherenceScore = 0;
  coherenceMarkers.forEach(m => {
    const escaped = m.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const hits = lower.match(new RegExp('\\b' + escaped + '\\b', 'g'));
    if (hits) coherenceScore += hits.length;
  });

  // --- Disfluency / natural speech markers (human text) ---
  const disfluencies = [
    "i think", "i feel", "i mean", "you know", "kind of", "sort of",
    "basically", "honestly", "literally", "actually", "really", "just",
    "anyway", "well,", "so,", "look,", "right?", "ok so",
  ];
  let naturalScore = 0;
  disfluencies.forEach(d => {
    if (lower.includes(d)) naturalScore++;
  });

  // --- Contraction absence (AI rarely contracts) ---
  const contractions = (lower.match(/n't\b|\bi'm\b|\bi've\b|\bi'll\b|\bit's\b|\bthat's\b|\bthey're\b|\bwe're\b|\byou're\b/g) || []).length;

  // --- Rhetorical questions (human) vs declarative-only (AI) ---
  const questions = (text.match(/\?/g) || []).length;
  const exclamations = (text.match(/!/g) || []).length;

  // --- Passive voice patterns (AI uses passive more) ---
  const passivePatterns = (lower.match(/\b(is|are|was|were|be|been|being)\s+\w+ed\b/g) || []).length;

  // --- Hedging language (AI often hedges with formal phrases) ---
  const hedges = (lower.match(/\b(may|might|could|would|should|appears to|seems to|tends to|is likely|it is possible)\b/g) || []).length;

  // --- Score calculation ---
  const coherenceRate = coherenceScore / Math.max(sentences.length, 1);
  let raw = 0.5;
  // High coherence per sentence → AI
  raw += Math.min(coherenceRate * 0.18, 0.20);
  // Passive voice → AI
  raw += Math.min(passivePatterns * 0.03, 0.09);
  // Hedging language → AI
  raw += Math.min(hedges * 0.025, 0.08);
  // Disfluencies → human
  raw -= naturalScore * 0.04;
  // Contractions → human
  raw -= contractions * 0.05;
  // Questions/exclamations → human engagement
  if (questions + exclamations > 2) raw -= 0.07;
  else if (questions + exclamations === 0 && wordCount > 60) raw += 0.05;

  const confidence = Math.max(0.04, Math.min(0.97, raw));
  return {
    confidence,
    wordCount,
    sentenceCount: sentences.length,
    sig1: coherenceScore,
    sig2: naturalScore + contractions
  };
}

// ===== VERDICT from confidence =====
function getVerdict(confidence) {
  if (confidence >= 0.70) return 'AI-Generated';
  if (confidence >= 0.55) return 'Likely AI';
  if (confidence >= 0.45) return 'Uncertain';
  if (confidence >= 0.30) return 'Likely Human';
  return 'Human-Written';
}

function getVerdictClass(confidence) {
  if (confidence >= 0.55) return 'ai';
  if (confidence >= 0.45) return 'uncertain';
  return 'human';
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
    document.querySelector(l.getAttribute('href'))?.scrollIntoView({ behavior: 'smooth' });
  }));
  window.addEventListener('scroll', () => {
    const y = window.scrollY + 100;
    document.querySelectorAll('.section,.hero').forEach(sec => {
      const id = sec.id;
      if (y >= sec.offsetTop && y < sec.offsetTop + sec.offsetHeight) {
        links.forEach(l => l.classList.toggle('active', l.getAttribute('href') === '#' + id));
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
    entries.forEach(e => {
      if (e.isIntersecting) {
        setTimeout(() => { e.target.style.width = e.target.dataset.accuracy + '%'; }, 200);
        obs.unobserve(e.target);
      }
    });
  }, { threshold: .3 });
  document.querySelectorAll('.acc-fill').forEach(b => obs.observe(b));

  // Scroll animations
  const obs2 = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting) {
        e.target.style.opacity = '1';
        e.target.style.transform = 'translateY(0)';
        obs2.unobserve(e.target);
      }
    });
  }, { threshold: .1 });
  document.querySelectorAll('.card,.team-card,.stat-box,.pipe-step').forEach(el => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(15px)';
    el.style.transition = 'opacity .5s,transform .5s';
    obs2.observe(el);
  });

  // Model selector
  document.querySelectorAll('.model-sel-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.model-sel-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      selectedModel = btn.dataset.model;
      const m = MODELS[selectedModel];
      document.getElementById('ind-sig1-name').textContent = m.sig1;
      document.getElementById('ind-sig2-name').textContent = m.sig2;
      document.getElementById('result-panel').classList.add('hidden');
      document.getElementById('empty-state').classList.remove('hidden');
    });
  });

  // Word counter
  const input = document.getElementById('det-input');
  const charCount = document.getElementById('char-count');
  if (input) {
    input.addEventListener('input', () => {
      charCount.textContent = input.value.trim().split(/\s+/).filter(w => w).length + ' words';
    });
  }

  document.getElementById('sample-ai')?.addEventListener('click', () => {
    input.value = SAMPLES.ai;
    input.dispatchEvent(new Event('input'));
  });
  document.getElementById('sample-human')?.addEventListener('click', () => {
    input.value = SAMPLES.human;
    input.dispatchEvent(new Event('input'));
  });

  // Analyze button
  document.getElementById('analyze-btn')?.addEventListener('click', () => {
    const text = input.value.trim();
    if (text.length < 20) { alert('Please enter at least 20 characters.'); return; }

    const model = MODELS[selectedModel];
    const r = model.analyze(text);
    const verdict = getVerdict(r.confidence);
    const verdictClass = getVerdictClass(r.confidence);

    document.getElementById('empty-state').classList.add('hidden');
    document.getElementById('result-panel').classList.remove('hidden');

    const v = document.getElementById('verdict');
    v.textContent = verdict;
    v.className = 'result-verdict ' + verdictClass;

    const badge = document.getElementById('result-model-badge');
    badge.textContent = model.badge;
    badge.className = 'result-model-badge ' + selectedModel;

    const circ = 2 * Math.PI * 50;
    const ring = document.getElementById('ring-fill');
    ring.style.strokeDasharray = circ;
    ring.style.strokeDashoffset = circ - r.confidence * circ;
    ring.style.stroke = verdictClass === 'ai' ? '#ef4444' : verdictClass === 'uncertain' ? '#f59e0b' : '#10b981';
    document.getElementById('conf-val').textContent = Math.round(r.confidence * 100) + '%';

    document.getElementById('ind-words').textContent = r.wordCount;
    document.getElementById('ind-sentences').textContent = r.sentenceCount;
    document.getElementById('ind-ai').textContent = r.sig1;
    document.getElementById('ind-human').textContent = r.sig2;
  });

  // Clear button
  document.getElementById('clear-btn')?.addEventListener('click', () => {
    input.value = '';
    charCount.textContent = '0 words';
    document.getElementById('result-panel').classList.add('hidden');
    document.getElementById('empty-state').classList.remove('hidden');
  });
});
