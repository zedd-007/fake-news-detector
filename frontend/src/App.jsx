import { useState } from "react";
import "./App.css";

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const EXAMPLES = {
  "Try a formal example":
    "The city council voted on Tuesday to approve a 45 million pound plan to upgrade bus routes over the next three years. Officials said the work would begin in April, subject to a final funding review.",
  "Try a sensational example":
    "BREAKING: You will NOT believe what the city council is hiding from you!!! Insiders reveal a SECRET plot to ban all cars by next week and the mainstream media is totally silent. SHARE this before they delete it!",
};

export default function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  function update(value) {
    setText(value);
    setResult(null);
    setError("");
  }

  async function check() {
    setLoading(true);
    setResult(null);
    setError("");
    try {
      const res = await fetch(`${API}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (!res.ok) throw new Error(res.status === 422
        ? "Paste between 100 and 20,000 characters of article text."
        : "The server had a problem. Try again in a moment.");
      setResult(await res.json());
    } catch (e) {
      setError(e instanceof TypeError
        ? "Can't reach the server. It may be waking up, so try again in a minute."
        : e.message);
    } finally {
      setLoading(false);
    }
  }

  const fake = result?.label === "fake";

  return (
    <main>
      <h1>Does this read like fake news?</h1>
      <p className="intro">
        A fine-tuned BERT model compares the writing style of your article with real
        and fake news it was trained on. It does not check facts.
      </p>

      <label htmlFor="article">Article text</label>
      <textarea id="article" value={text} maxLength={20000}
        onChange={(e) => update(e.target.value)}
        placeholder="Paste the headline and body of an English news article" />

      <div className="row">
        <button className="primary" onClick={check}
          disabled={loading || text.trim().length < 100}>
          {loading ? "Checking…" : "Check article"}
        </button>
        <span>{text.length < 100 ? `${100 - text.length} more characters needed` : ""}</span>
      </div>
      <div className="row">
        {Object.entries(EXAMPLES).map(([name, value]) => (
          <button key={name} className="link" onClick={() => update(value)}>{name}</button>
        ))}
      </div>

      <div aria-live="polite">
        {error && <p className="error">{error}</p>}
        {result && (
          <section className={fake ? "verdict fake" : "verdict real"}>
            <h2>{fake ? "Reads like fake news" : "Reads like real news"}</h2>
            <meter min="0" max="1" value={result.fake_probability} />
            <p>Model score for fake: {(result.fake_probability * 100).toFixed(1)}%</p>
            <p>Only the first part of long articles is read. Verify claims with trusted sources.</p>
          </section>
        )}
      </div>
    </main>
  );
}
