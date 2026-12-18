// PawSponsor — in-browser ONNX inference for long-stay risk.
// Feature order MUST match work/feature_spec.json (categorical block, then numeric).
const FEATURES = ["Type","Breed1","Breed2","Gender","Color1","Color2","Color3",
  "MaturitySize","FurLength","Vaccinated","Dewormed","Sterilized","Health","State",
  "Age","Quantity","Fee","VideoAmt","PhotoAmt","DescLen","HasName"];

const SAMPLES = [
  { name: "Rocky", Type:1, Breed1:0, Breed2:0, Gender:1, Age:96, Color1:2, Color2:0, Color3:0,
    MaturitySize:3, FurLength:1, Vaccinated:3, Dewormed:3, Sterilized:2, Health:1,
    State:41326, Quantity:1, Fee:0, PhotoAmt:1, VideoAmt:0, desc:"" },
  { name: "Mimi", Type:2, Breed1:0, Breed2:0, Gender:2, Age:2, Color1:1, Color2:2, Color3:0,
    MaturitySize:1, FurLength:2, Vaccinated:1, Dewormed:1, Sterilized:2, Health:1,
    State:41326, Quantity:3, Fee:0, PhotoAmt:8, VideoAmt:1,
    desc:"Playful kitten, litter trained, loves people. Ready for a forever home today!" },
  { name: "", Type:2, Breed1:0, Breed2:0, Gender:2, Age:36, Color1:3, Color2:0, Color3:0,
    MaturitySize:2, FurLength:3, Vaccinated:2, Dewormed:2, Sterilized:3, Health:0,
    State:41326, Quantity:1, Fee:0, PhotoAmt:2, VideoAmt:0, desc:"Shy." },
];

const CATEGORICAL = ["Type","Breed1","Breed2","Gender","Color1","Color2","Color3",
  "MaturitySize","FurLength","Vaccinated","Dewormed","Sterilized","Health","State"];
let session = null;
let catMapping = null; // raw code -> consecutive index, as used in training
let topFactors = ["Age", "PhotoAmt", "Breed1", "Fee", "Sterilized"];

async function init() {
  try {
    session = await ort.InferenceSession.create("model.onnx");
    document.getElementById("status").textContent = "model ready — inference runs 100% in your browser";
  } catch (e) {
    document.getElementById("status").textContent = "model failed to load: " + e.message;
  }
  try {
    const m = await (await fetch("metrics.json")).json();
    if (m.top_features_gain) topFactors = m.top_features_gain.map(r => r[0]);
  } catch (e) { /* metrics are optional */ }
  try {
    catMapping = await (await fetch("cat_mapping.json")).json();
  } catch (e) { /* identity mapping fallback */ }
}

function readForm() {
  const v = {};
  for (const f of FEATURES) {
    if (f === "DescLen" || f === "HasName") continue;
    const el = document.getElementById("f-" + f);
    v[f] = el ? parseFloat(el.value || "0") : 0;
  }
  const desc = document.getElementById("f-desc").value || "";
  const name = document.getElementById("f-name").value || "";
  v.DescLen = desc.length;
  v.HasName = name.trim() ? 1 : 0;
  if (catMapping) {
    for (const c of CATEGORICAL) {
      const m = catMapping[c];
      if (m && m[String(v[c])] !== undefined) v[c] = m[String(v[c])];
      else if (m) v[c] = 0; // unseen code -> bucket of raw code 0 / first bucket
    }
  }
  return { v, desc, name };
}

async function predict(v) {
  const input = new Float32Array(FEATURES.map(f => v[f]));
  const tensor = new ort.Tensor("float32", input, [1, FEATURES.length]);
  const out = await session.run({ [session.inputNames[0]]: tensor });
  const second = out[session.outputNames[1]];
  if (second && second.data && second.data.length === 2) return second.data[1];
  const first = out[session.outputNames[0]];
  return first.data[0];
}

function sponsorPage(name, risk, v) {
  const pet = name || "This pet";
  const food = 3, medical = v.Health >= 2 ? 8 : 4, care = 2;
  const total = food + medical + care;
  const pct = Math.round(risk * 100);
  return `
    <h3>🐾 Sponsor ${pet} — $${total}/week, itemised</h3>
    <table>
      <tr><th>Item</th><th>Per week</th></tr>
      <tr><td>Food &amp; litter</td><td>$${food}</td></tr>
      <tr><td>Medical fund ${v.Health >= 2 ? "(needs treatment)" : "(checkups &amp; vaccines)"}</td><td>$${medical}</td></tr>
      <tr><td>Shelter care &amp; cleaning</td><td>$${care}</td></tr>
      <tr><th>Total</th><th>$${total}/week</th></tr>
    </table>
    <p>Long-stay risk: <b>${pct}%</b>. Pets like ${pet} wait the longest, so this page is
    promoted first. Sponsorship is a recurring micro-payment to the shelter for this
    specific pet — when ${pet} is adopted, remaining funds roll to the next long-stay pet.</p>
    <div class="bar"><div style="width:${Math.min(100, pct)}%"></div></div>
    <p class="muted">Share card: "I sponsor ${pet} — $${total}/week covers food, medical and care while they wait for a home. 🐾 #PawSponsor"</p>`;
}

document.querySelectorAll("[data-sample]").forEach(btn => {
  btn.addEventListener("click", () => {
    const s = SAMPLES[Number(btn.dataset.sample)];
    for (const f of FEATURES) {
      if (f === "DescLen" || f === "HasName") continue;
      const el = document.getElementById("f-" + f);
      if (el && s[f] !== undefined) el.value = s[f];
    }
    document.getElementById("f-name").value = s.name;
    document.getElementById("f-desc").value = s.desc;
  });
});

document.getElementById("pet-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (!session) { alert("Model is still loading, try again in a moment."); return; }
  const { v, name } = readForm();
  const risk = await predict(v);
  const pct = Math.round(risk * 100);
  document.getElementById("result-card").hidden = false;
  document.getElementById("score").textContent = pct + "%";
  document.getElementById("score-bar").style.width = pct + "%";
  document.getElementById("score-note").textContent =
    risk >= 0.5 ? "High long-stay risk — this pet gets a sponsor page first." :
    risk >= 0.3 ? "Moderate long-stay risk — a sponsor page still helps." :
                  "Lower long-stay risk — likely to be adopted sooner.";
  const friendly = { Age:"age", PhotoAmt:"number of photos", Breed1:"breed",
    Fee:"adoption fee", Sterilized:"sterilization status", DescLen:"description length",
    Type:"pet type", Gender:"gender", MaturitySize:"size", Quantity:"group size" };
  document.getElementById("factors").innerHTML =
    topFactors.slice(0, 5).map(f => `<li>${friendly[f] || f}</li>`).join("");
  document.getElementById("sponsor-card").hidden = false;
  document.getElementById("sponsor-body").innerHTML = sponsorPage(name, risk, v);
});

init();
