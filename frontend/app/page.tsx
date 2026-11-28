"use client";

import { useEffect, useState } from "react";

const API_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8001"
).replace(/\/+$/, "");

const STORAGE_KEY = "banoqabil_chat_history";

type Source = {
  title: string;
  url: string;
};

type Context = {
  title?: string;
  url?: string;
  score?: number;
  rerank_score?: number;
};

type Message = {
  id: number;
  role: "user" | "assistant";
  content: string;
  sources: Source[];
  question?: string | null;
  contexts?: Context[];
  elapsed_time?: number;
  feedback?: "good" | "bad" | null;
};

const WELCOME =
  "Assalam-o-Alaikum! I am the Bano Qabil AI Assistant. How can I help you today?";

const SUGGESTED = [
  "What courses are offered by Bano Qabil?",
  "What is the security deposit amount?",
  "How can I register for Bano Qabil?",
  "Where are the Bano Qabil campuses?",
];

const SIDEBAR_SUGGESTIONS = [
  {
    label: "Explore Courses",
    query: "What courses are offered by Bano Qabil?",
  },
  {
    label: "Course Duration",
    query: "What is the duration of Bano Qabil courses?",
  },
  {
    label: "Prerequisites",
    query: "What are the prerequisites for Bano Qabil courses?",
  },
  {
    label: "Campus Information",
    query: "Tell me about Bano Qabil campuses.",
  },
  {
    label: "General Information",
    query: "Tell me about Bano Qabil.",
  },
];

// Professional avatars
function Avatar({ role }: { role: "user" | "assistant" }) {
  const isUser = role === "user";

  return (
    <div
      className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-full border ${isUser
        ? "border-sky-400/25 bg-sky-500/10 text-sky-300"
        : "border-emerald-400/25 bg-emerald-500/10 text-emerald-300"
        }`}
    >
      {isUser ? (
        <svg
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.6"
          className="h-5 w-5"
        >
          <circle cx="12" cy="8" r="3.5" />
          <path
            d="M5 20c.5-4 3-6 7-6s6.5 2 7 6"
            strokeLinecap="round"
          />
        </svg>
      ) : (
        <svg
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.6"
          className="h-5 w-5"
        >
          <rect x="4" y="6" width="16" height="13" rx="4" />
          <path
            d="M12 3v3M9 11h.01M15 11h.01M9 15h6"
            strokeLinecap="round"
          />
          <path d="M2 11v3M22 11v3" strokeLinecap="round" />
        </svg>
      )}
    </div>
  );
}

// Realistic copy button (defined OUTSIDE Home so it keeps its state)
function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (err) {
      console.error("Copy failed:", err);
    }
  }

  return (
    <button
      onClick={handleCopy}
      title="Copy message"
      className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs transition-all duration-300 ${copied
        ? "bg-emerald-500/15 text-emerald-300"
        : "text-gray-400 hover:bg-emerald-500/10 hover:text-emerald-300"
        }`}
    >
      {copied ? (
        <svg
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          className="h-4 w-4"
        >
          <path d="M20 6 9 17l-5-5" />
        </svg>
      ) : (
        <svg
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
          strokeLinejoin="round"
          className="h-4 w-4"
        >
          <rect x="9" y="9" width="11" height="11" rx="2.5" />
          <path d="M5 15V6.5A2.5 2.5 0 0 1 7.5 4H15" />
        </svg>
      )}
      {copied ? "Copied!" : "Copy"}
    </button>
  );
}

export default function Home() {
  const [message, setMessage] = useState("");
  const [history, setHistory] = useState<Message[]>([]);
  const [loading, setLoading] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [apiOnline, setApiOnline] = useState(false);
  const [error, setError] = useState("");

    // Load saved conversation from this browser
  useEffect(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);

      if (saved) {
        const parsed = JSON.parse(saved);

        if (Array.isArray(parsed)) {
          setHistory(parsed);
        }
      }
    } catch (err) {
      console.error("Could not read saved chat:", err);
    }

    setHistoryLoading(false);

    // Check whether the backend is online
    fetch(`${API_URL}/`)
      .then((res) => setApiOnline(res.ok))
      .catch(() => setApiOnline(false));
  }, []);

    // Save conversation in this browser only
  function saveHistory(updatedHistory: Message[]) {
    try {
      // Keep the last 50 messages so storage never fills up
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify(updatedHistory.slice(-50))
      );
      return true;
    } catch (err) {
      console.error("Could not save chat:", err);
      return false;
    }
  }

  // Send question using real-time streaming
  async function sendQuestion(question?: string) {
    const query = (question ?? message).trim();

    if (!query || loading) return;

    setMessage("");
    setError("");
    setLoading(true);

    const userMessage: Message = {
      id: Date.now(),
      role: "user",
      content: query,
      sources: [],
    };

    const assistantMessage: Message = {
      id: Date.now() + 1,
      role: "assistant",
      content: "",
      sources: [],
      question: query,
      contexts: [],
      elapsed_time: 0,
      feedback: null,
    };

    const updatedHistory = [...history, userMessage];

    setHistory([...updatedHistory, assistantMessage]);

    await saveHistory(updatedHistory);

    try {
      const response = await fetch(`${API_URL}/chat/stream`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        body: JSON.stringify({ question: query }),
      });

      if (!response.ok) {
        let errorMessage = "Sorry, something went wrong.";

        try {
          const data = await response.json();
          errorMessage = data.detail || errorMessage;
        } catch {
          // Keep default error message
        }

        throw new Error(errorMessage);
      }

      if (!response.body) {
        throw new Error("Streaming response is not supported.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();

      let buffer = "";
      let completed = false;

      function processEvent(block: string) {
        const lines = block.split("\n");

        let eventName = "message";
        let dataText = "";

        for (const line of lines) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          }

          if (line.startsWith("data:")) {
            dataText += line.slice(5).trim();
          }
        }

        if (!dataText) return;

        const data = JSON.parse(dataText);

        // Sources and retrieved context
        if (eventName === "meta") {
          assistantMessage.sources = data.sources || [];
          assistantMessage.contexts = data.contexts || [];

          setHistory([
            ...updatedHistory,
            { ...assistantMessage },
          ]);
        }

        // Incoming answer text
        if (eventName === "token") {
          assistantMessage.content += data.content || "";

          setHistory([
            ...updatedHistory,
            { ...assistantMessage },
          ]);
        }

        // Stream completed
        if (eventName === "done") {
          assistantMessage.elapsed_time = data.elapsed_time || 0;
          completed = true;

          setHistory([
            ...updatedHistory,
            { ...assistantMessage },
          ]);
        }

        // Backend error
        if (eventName === "error") {
          throw new Error(
            data.message || "Something went wrong."
          );
        }
      }

      while (true) {
        const { value, done } = await reader.read();

        if (done) break;

        buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

        const blocks = buffer.split("\n\n");

        buffer = blocks.pop() || "";

        for (const block of blocks) {
          processEvent(block);
        }
      }

      buffer += decoder.decode();

      if (buffer.trim()) {
        processEvent(buffer);
      }

      if (!completed) {
        throw new Error("The streaming connection ended unexpectedly.");
      }

      const finalHistory = [
        ...updatedHistory,
        assistantMessage,
      ];

      setHistory(finalHistory);
      await saveHistory(finalHistory);

      setApiOnline(true);
    } catch (err) {
      const errorMessage =
        err instanceof Error
          ? err.message
          : "Unable to connect to the assistant.";

      setError(errorMessage);

      // Preserve any partial answer already received
      if (assistantMessage.content) {
        const finalHistory = [
          ...updatedHistory,
          assistantMessage,
        ];

        setHistory(finalHistory);
        await saveHistory(finalHistory);
      } else {
        setHistory(updatedHistory);
        void saveHistory(updatedHistory);
      }
    } finally {
      setLoading(false);
    }
  }

    // Clear conversation
  function clearChat() {
    if (loading) return;

    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore
    }

    setHistory([]);
    setError("");
  }

  // Submit feedback
  async function submitFeedback(
    msg: Message,
    rating: "good" | "bad"
  ) {
    if (msg.feedback) return;

    try {
      const response = await fetch(`${API_URL}/feedback`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          question: msg.question || "",
          answer: msg.content,
          rating,
          sources: (msg.sources || []).map((source) => source.url),
        }),
      });

      if (!response.ok) {
        throw new Error("Feedback could not be saved.");
      }

      const updatedHistory = history.map((item) =>
        item.id === msg.id ? { ...item, feedback: rating } : item
      );

      setHistory(updatedHistory);
      await saveHistory(updatedHistory);
    } catch {
      setError("Your feedback could not be saved. Please try again.");
    }
  }

  const hasConversation = history.length > 0;
  const lastMsg = history[history.length - 1];

  // Hide the empty assistant message while waiting for the first token
  const visibleHistory = history.filter(
    (msg) => !(msg.role === "assistant" && !msg.content)
  );

  // Show typing dots only until the first token arrives
  const showTyping =
    loading &&
    (!lastMsg || lastMsg.role !== "assistant" || !lastMsg.content);

  return (
    <main className="relative min-h-screen overflow-hidden bg-[#080d0c] text-white">

      {/* Animated background */}
      <div className="pointer-events-none absolute -left-40 top-20 h-96 w-96 animate-pulse rounded-full bg-emerald-500/10 blur-[120px]" />
      <div className="pointer-events-none absolute -right-40 bottom-10 h-96 w-96 animate-pulse rounded-full bg-green-400/10 blur-[120px]" />

      <div className="relative flex min-h-screen">

        {/* Sidebar */}
        <aside className="hidden w-72 shrink-0 border-r border-white/10 bg-[#0d1512]/90 p-6 backdrop-blur-xl md:flex md:flex-col">

          <div>
            <div className="mb-2 text-4xl">🎓</div>

            <h1 className="text-2xl font-extrabold tracking-tight text-emerald-50">
              Qabil Star Hub
            </h1>

            <p className="mt-2 text-xs leading-6 text-gray-400">
              Your Learning Journey Starts Here
            </p>

            <span className="mt-4 inline-block rounded-full border border-emerald-400/20 bg-emerald-500/10 px-3 py-1.5 text-[9px] font-bold tracking-[2px] text-emerald-300">
              STUDENT SUPPORT
            </span>
          </div>

          <button
            onClick={clearChat}
            disabled={loading}
            className="mt-9 rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3 text-left text-sm font-medium text-emerald-300 transition-all duration-300 hover:scale-[1.02] hover:bg-emerald-500/20 disabled:opacity-40"
          >
            + New Chat
          </button>

          <div className="mt-10 text-xs font-semibold uppercase tracking-widest text-gray-500">
            What can I help you with?
          </div>

          <div className="mt-4 space-y-2">
            {SIDEBAR_SUGGESTIONS.map((item) => (
              <button
                key={item.label}
                onClick={() => sendQuestion(item.query)}
                disabled={loading}
                className="w-full rounded-xl border border-white/[0.06] bg-white/[0.03] px-3 py-3 text-left text-sm text-gray-300 transition-all duration-300 hover:translate-x-1 hover:border-emerald-400/30 hover:bg-emerald-500/10 hover:text-emerald-200 disabled:opacity-40"
              >
                {item.label}
                <span className="float-right text-emerald-400">↗</span>
              </button>
            ))}
          </div>

          <div className="mt-auto border-t border-white/10 pt-5">
            <button
              onClick={clearChat}
              disabled={loading}
              className="w-full rounded-xl px-3 py-2 text-left text-sm text-gray-400 transition hover:bg-red-500/10 hover:text-red-300 disabled:opacity-40"
            >
              <span className="mr-2">⌫</span>
              Clear Chat
            </button>

            <p className="mt-5 text-[11px] leading-5 text-gray-600">
              Powered by Hybrid RAG
              <br />
              Pinecone + Groq
            </p>
          </div>
        </aside>

        {/* Main Chat */}
        <section className="flex min-h-screen min-w-0 flex-1 flex-col">

          {/* Header */}
          <header className="sticky top-0 z-20 flex items-center justify-between border-b border-white/10 bg-[#080d0c]/85 px-5 py-4 backdrop-blur-xl md:px-8">

            <div>
              <h1 className="text-sm font-semibold md:text-base">
                Bano Qabil Assistant
              </h1>

              <p className="mt-1 flex items-center gap-2 text-[11px] text-gray-400">
                <span
                  className={`h-2 w-2 rounded-full ${apiOnline
                    ? "animate-pulse bg-emerald-400"
                    : "bg-amber-400"
                    }`}
                />
                {apiOnline ? "Online and ready to help" : "Connecting..."}
              </p>
            </div>

            <div className="rounded-full border border-emerald-500/30 bg-emerald-500/5 px-3 py-2 text-[10px] text-emerald-300 md:px-4 md:text-xs">
              ✦ AI Powered
            </div>
          </header>

          {/* Conversation Area */}
          <div className="mx-auto flex w-full max-w-4xl flex-1 flex-col px-4 py-8 md:px-8">

            {historyLoading ? (
              <div className="flex flex-1 items-center justify-center">
                <div className="loader-circle" />
              </div>
            ) : !hasConversation ? (

              <div className="flex flex-1 flex-col items-center justify-center py-8">

                {/* Animated orb */}
                <div className="group relative mb-8 flex h-24 w-24 items-center justify-center md:h-28 md:w-28">
                  <div className="absolute inset-0 animate-ping rounded-full border border-emerald-400/20" />
                  <div className="absolute inset-2 animate-pulse rounded-full bg-emerald-500/20 blur-xl" />

                  <div className="relative flex h-20 w-20 items-center justify-center rounded-3xl border border-emerald-300/40 bg-gradient-to-br from-emerald-400/30 to-green-900/50 text-4xl text-emerald-300 shadow-[0_0_50px_rgba(16,185,129,0.2)] transition-transform duration-500 group-hover:rotate-12 group-hover:scale-110 md:h-24 md:w-24 md:text-5xl">
                    ✦
                  </div>
                </div>

                <div className="animate-fade-in text-center">
                  <h2 className="text-3xl font-extrabold tracking-tight md:text-4xl lg:text-5xl">
                    <span className="bg-gradient-to-r from-white via-emerald-200 to-emerald-400 bg-clip-text text-transparent">
                      Bano Qabil
                    </span>
                    <br />
                    <span className="text-white">Assistant</span>
                  </h2>

                  <p className="mx-auto mt-5 max-w-xl text-sm leading-7 text-gray-400 md:text-base">
                    Your intelligent guide to courses, admissions,
                    registration and learning opportunities.
                  </p>
                </div>

                {/* Welcome message */}
                <div className="mt-8 flex w-full max-w-2xl items-center gap-3 rounded-2xl border border-emerald-400/15 bg-[#14231f]/80 p-4 shadow-xl backdrop-blur-xl">
                  <Avatar role="assistant" />

                  <p className="text-sm leading-6 text-gray-200">
                    {WELCOME}
                  </p>
                </div>

                {/* Suggested questions */}
                <div className="mt-8 w-full max-w-2xl">
                  <p className="mb-3 text-xs font-semibold text-gray-400">
                    Try asking:
                  </p>

                  <div className="grid gap-3 sm:grid-cols-2">
                    {SUGGESTED.map((question, index) => (
                      <button
                        key={question}
                        style={{
                          animationDelay: `${index * 100}ms`,
                        }}
                        onClick={() => sendQuestion(question)}
                        disabled={loading}
                        className="animate-slide-up group rounded-2xl border border-white/10 bg-white/[0.03] p-4 text-left text-sm text-gray-300 backdrop-blur-md transition-all duration-300 hover:-translate-y-1 hover:border-emerald-400/40 hover:bg-emerald-400/[0.08] hover:shadow-lg hover:shadow-emerald-500/5 disabled:opacity-40"
                      >
                        <span className="flex items-center justify-between gap-3">
                          {question}
                          <span className="text-lg text-emerald-400 transition-transform duration-300 group-hover:translate-x-1 group-hover:-translate-y-1">
                            ↗
                          </span>
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              </div>

            ) : (

              <div className="space-y-6">

                {visibleHistory.map((msg) => {
                  // True only while this assistant message is still streaming
                  const isStreaming = loading && msg.id === lastMsg?.id;

                  return (
                    <div
                      key={msg.id}
                      className={`flex gap-3 ${msg.role === "user"
                        ? "flex-row-reverse"
                        : "flex-row"
                        }`}
                    >

                      {/* Professional avatar */}
                      <Avatar role={msg.role} />

                      <div
                        className={`min-w-0 max-w-[88%] rounded-2xl border p-4 md:max-w-[80%] ${msg.role === "user"
                          ? "border-emerald-500/30 bg-[#123027]/90"
                          : "border-white/10 bg-[#182b24]/90"
                          }`}
                      >

                        {/* Bot bubble heading */}
                        {msg.role === "assistant" && (
                          <div className="mb-2 flex items-center gap-2 border-b border-white/10 pb-2">
                            <span className="text-xs font-semibold tracking-wide text-emerald-300">
                              Bano Qabil Assistant
                            </span>
                          </div>
                        )}

                        {/* Message and Copy */}
                        <div>
                          <p className="whitespace-pre-wrap break-words text-sm leading-7 text-gray-100">
                            {msg.content}
                          </p>

                          {!isStreaming && (
                            <div className="mt-3 flex justify-end border-t border-white/10 pt-2">
                              <CopyButton text={msg.content} />
                            </div>
                          )}
                        </div>

                        {/* Source links */}
                        {msg.role === "assistant" &&
                          msg.sources?.length > 0 && (
                            <div className="mt-4 border-t border-white/10 pt-3">
                              <p className="mb-2 text-[11px] font-semibold text-emerald-300">
                                Sources
                              </p>

                              <div className="flex flex-wrap gap-2">
                                {msg.sources.map((source, index) => (
                                  <a
                                    key={`${source.url}-${index}`}
                                    href={source.url}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    className="rounded-lg border border-emerald-400/20 bg-emerald-500/5 px-3 py-2 text-xs text-emerald-200 transition hover:bg-emerald-500/15"
                                  >
                                    {source.title} ↗
                                  </a>
                                ))}
                              </div>
                            </div>
                          )}

                        {/* Retrieved context details */}
                        {msg.role === "assistant" &&
                          msg.contexts &&
                          msg.contexts.length > 0 && (
                            <details className="mt-4 border-t border-white/10 pt-3">
                              <summary className="cursor-pointer text-xs font-medium text-gray-400 transition hover:text-emerald-300">
                                View Retrieved Sources (
                                {msg.contexts.length})
                              </summary>

                              <div className="mt-3 space-y-3">
                                {msg.contexts.map((item, index) => (
                                  <div
                                    key={index}
                                    className="rounded-xl border border-white/5 bg-black/20 p-3"
                                  >
                                    <p className="text-xs font-medium text-gray-200">
                                      {index + 1}. {item.title || "Source"}
                                    </p>

                                    {typeof item.rerank_score === "number" && (
                                      <p className="mt-1 text-[11px] text-gray-500">
                                        Reranking Score: {item.rerank_score.toFixed(3)}
                                      </p>
                                    )}

                                    {item.url?.startsWith("http") && (
                                      <a
                                        href={item.url}
                                        target="_blank"
                                        rel="noopener noreferrer"
                                        className="mt-2 inline-block text-xs text-emerald-400 hover:underline"
                                      >
                                        Open Source ↗
                                      </a>
                                    )}
                                  </div>
                                ))}
                              </div>
                            </details>
                          )}

                        {/* Response time */}
                        {msg.role === "assistant" &&
                          typeof msg.elapsed_time === "number" &&
                          msg.elapsed_time > 0 && (
                            <p className="mt-3 text-[10px] text-gray-500">
                              ⏱ Response generated in{" "}
                              {msg.elapsed_time.toFixed(2)} seconds
                            </p>
                          )}

                        {/* Feedback (only after the answer is complete) */}
                        {msg.role === "assistant" &&
                          msg.question &&
                          !isStreaming && (
                            <div className="mt-3 flex items-center gap-3 border-t border-white/10 pt-3">
                              <span className="text-[11px] text-gray-500">
                                Was this helpful?
                              </span>

                              <button
                                onClick={() => submitFeedback(msg, "good")}
                                disabled={!!msg.feedback}
                                title="Helpful"
                                className={`rounded-lg px-2 py-1 text-sm transition ${msg.feedback === "good"
                                  ? "bg-emerald-500/20 text-emerald-300"
                                  : "text-gray-400 hover:bg-emerald-500/10 hover:text-emerald-300"
                                  } disabled:cursor-default`}
                              >
                                👍
                              </button>

                              <button
                                onClick={() => submitFeedback(msg, "bad")}
                                disabled={!!msg.feedback}
                                title="Not helpful"
                                className={`rounded-lg px-2 py-1 text-sm transition ${msg.feedback === "bad"
                                  ? "bg-red-500/20 text-red-300"
                                  : "text-gray-400 hover:bg-red-500/10 hover:text-red-300"
                                  } disabled:cursor-default`}
                              >
                                👎
                              </button>

                              {msg.feedback && (
                                <span className="text-[10px] text-emerald-400">
                                  Thank you for your feedback!
                                </span>
                              )}
                            </div>
                          )}
                      </div>
                    </div>
                  );
                })}

                {/* Three funky animated dots */}
                {showTyping && (
                  <div className="flex gap-3">
                    <Avatar role="assistant" />

                    <div className="min-w-0 rounded-2xl border border-white/10 bg-[#182b24]/90 p-4">
                      {/* Bubble heading */}
                      <div className="mb-2 flex items-center gap-2 border-b border-white/10 pb-2">
                        <span className="text-xs font-semibold tracking-wide text-emerald-300">
                          Bano Qabil Assistant
                        </span>
                      </div>

                      {/* Dots */}
                      <div className="flex items-center gap-2 px-1 py-2">
                        <span className="funky-dot funky-dot-one" />
                        <span className="funky-dot funky-dot-two" />
                        <span className="funky-dot funky-dot-three" />
                      </div>
                    </div>
                  </div>
                )}

              </div>
            )}

            {/* Error message */}
            {error && (
              <div className="mt-5 rounded-xl border border-red-400/20 bg-red-500/10 p-3 text-sm text-red-300">
                {error}
                <button
                  onClick={() => setError("")}
                  className="ml-3 text-red-200 underline"
                >
                  Dismiss
                </button>
              </div>
            )}
          </div>

          {/* Input */}
          <div className="sticky bottom-0 z-10 mx-auto w-full max-w-4xl bg-[#080d0c]/90 px-4 pb-5 pt-3 backdrop-blur-xl md:px-8">

            <div className="group flex items-center gap-2 rounded-2xl border border-white/10 bg-[#111b17]/95 p-2 shadow-xl backdrop-blur-xl transition-all duration-300 focus-within:border-emerald-400/50 focus-within:shadow-[0_0_30px_rgba(16,185,129,0.08)]">

              <input
                value={message}
                onChange={(e) => setMessage(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    sendQuestion();
                  }
                }}
                disabled={loading}
                placeholder="Ask anything about Bano Qabil..."
                className="min-w-0 flex-1 bg-transparent px-3 py-3 text-sm text-white outline-none placeholder:text-gray-500 disabled:opacity-50"
              />

              <button
                onClick={() => sendQuestion()}
                disabled={!message.trim() || loading}
                className="rounded-xl bg-gradient-to-r from-emerald-500 to-green-400 px-5 py-3 text-sm font-bold text-black shadow-lg shadow-emerald-500/10 transition-all duration-300 hover:scale-105 hover:shadow-emerald-500/30 active:scale-95 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {loading ? "..." : "Send ↑"}
              </button>
            </div>

            <p className="mt-3 text-center text-[10px] text-gray-600">
              Bano Qabil Assistant | Powered by Rafia Najam
            </p>
          </div>
        </section>
      </div>
    </main>
  );
}
