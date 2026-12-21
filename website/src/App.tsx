import { useEffect, useRef, useState } from "react";
import { ImpossibleEye as Symbol } from "./components/ImpossibleEye";
import { SystemDrawing } from "./components/SystemDrawing";
import { SurrealStudy } from "./components/SurrealStudy";
import { ContactModal, type ContactPreset } from "./components/ContactModal";
import { HeroCanvas } from "./components/HeroCanvas";
import releaseManifest from "../release-manifest.json";

const repository = `https://github.com/${releaseManifest.repository}`;
const releaseTag = `${repository}/releases/tag/${releaseManifest.tag}`;
const releaseDownloadBase = `${repository}/releases/download/${releaseManifest.tag}`;
const releaseInstallerScript = `${repository}/blob/${releaseManifest.tag}/studio/installer/install_studio.sh`;

type PlatformId = "windows" | "macos" | "linux";

interface ReleaseArtifact {
  filename: string;
  sha256: string;
  label: string;
  os: PlatformId | "all";
}

const releaseArtifacts = releaseManifest.assets as ReleaseArtifact[];
function requireReleaseArtifact(
  predicate: (artifact: ReleaseArtifact) => boolean,
  description: string,
): ReleaseArtifact {
  const artifact = releaseArtifacts.find(predicate);
  if (!artifact) {
    throw new Error(`The release manifest must provide ${description}.`);
  }
  return artifact;
}

const windowsInstaller = releaseArtifacts.find(
  (artifact) => artifact.filename === "PolysomStudioSetup.exe",
);
const windowsPortable = requireReleaseArtifact(
  (artifact) => artifact.os === "windows" && artifact.filename.endsWith(".zip"),
  "a Windows portable bundle",
);
const macosBundle = requireReleaseArtifact(
  (artifact) => artifact.os === "macos" && artifact.filename.endsWith(".tar.gz"),
  "a macOS application bundle",
);
const linuxBundle = requireReleaseArtifact(
  (artifact) => artifact.os === "linux" && artifact.filename.endsWith(".tar.gz"),
  "a Linux application bundle",
);
const pythonWheel = requireReleaseArtifact(
  (artifact) => artifact.filename.endsWith(".whl"),
  "a Python wheel",
);

function detectClientOs(): PlatformId {
  if (typeof navigator === "undefined") return "linux";
  const ua = `${navigator.userAgent || ""} ${navigator.platform || ""}`.toLowerCase();
  if (ua.includes("win")) return "windows";
  if (ua.includes("mac") || ua.includes("darwin")) return "macos";
  return "linux";
}

const researchPapers = [
  {
    id: "centroidsteer",
    number: "Paper 01",
    title:
      "CentroidSteer: Activation-Guided Low-Rank Subspace Optimization on the Stiefel Manifold for Sparse Mixture-of-Experts",
    summary:
      "Formalizes orthogonal direct-sum gradient steering, Grassmann parallel transport, and sub-byte MoE optimizer state across 5-seed FineWeb-Edu validation.",
    pdfHref: "/papers/centroidsteer.pdf",
    sourceHref: `${repository}/tree/main/papers/paper1_centroidsteer`,
    contact: "founder@lucidmachines.co",
    bibtex: `@misc{bhardwaj2026centroidsteer,\n  title={CentroidSteer: Activation-Guided Low-Rank Subspace Optimization on the Stiefel Manifold for Sparse Mixture-of-Experts},\n  author={Bhardwaj, Yash},\n  note={Lucid Machines Preprint (CC BY 4.0)},\n  year={2026}\n}`,
  },
  {
    id: "triune",
    number: "Paper 02",
    title:
      "Triune: A Memory-Virtualizing and Constant-State Transformer Architecture for Long-Context Autoregressive Models",
    summary:
      "Introduces hierarchical Reflex-Limbic-Cortex dynamic exits, Vectorized Gated Linear Attention with O(1) decode state, and activation-checkpointed Layer Streaming.",
    pdfHref: "/papers/triune_architecture.pdf",
    sourceHref: `${repository}/tree/main/papers/paper2_triune_systems`,
    contact: "founder@lucidmachines.co",
    bibtex: `@misc{bhardwaj2026triune,\n  title={Triune: A Memory-Virtualizing and Constant-State Transformer Architecture for Long-Context Autoregressive Models},\n  author={Bhardwaj, Yash},\n  note={Lucid Machines Preprint (CC BY 4.0)},\n  year={2026}\n}`,
  },
];

const systems = [
  {
    name: "Polysom Studio",
    category: "The workspace",
    description:
      "From an architecture on a canvas to a model running on your machine. A native environment for training, fine-tuning, inspecting, and serving language models — with Hub dataset search, cache and activation, conversation search, and 6 perceptual themes.",
    features: ["Visual model builder", "Hub dataset cache", "6 perceptual themes"],
    command: "kcx studio",
    link: releaseTag,
    action: `Download ${releaseManifest.tag}`,
  },
  {
    name: "Triune Engine",
    category: "The infrastructure",
    description:
      "The systems beneath the model. A hardware-aware training and inference stack with sparse experts, fused operators, and memory-conscious layer streaming.",
    features: ["Linear attention", "Sparse mixture of experts", "Layer streaming"],
    command: "import lucid_machines",
    link: `${repository}/blob/main/docs/FRAMEWORK.md`,
    action: "Inside the engine",
  },
  {
    name: "CentroidSteer",
    category: "The optimizer",
    description:
      "Rethinking how optimization uses memory. An orthogonal direct-sum MoE optimizer capturing over 92% of routed gradient energy at <0.30 bytes/param across 5-seed FineWeb-Edu validation.",
    features: ["<0.30 B/p expert state", "Grassmann transport", "5-seed FineWeb-Edu validation"],
    command: "lucid_machines.CentroidSteer",
    link: `${repository}/blob/main/benchmarks/CENTROIDSTEER_UPGRADE_VALIDATION_REPORT.md`,
    action: "Read the 5-seed validation",
  },
];

const programs = [
  {
    number: "01",
    title: "Intelligence that adapts.",
    label: "Adaptive computation",
    description:
      "Not every problem needs the same amount of computation. We study multi-exit architectures, calibrated early exits, and self-speculative decoding to make model depth a decision—not a constant.",
    detail: "Reflex → Limbic → Cortex",
    link: `${repository}/blob/main/benchmarks/DYNAMIC_EXITS_REPORT.md`,
    linkText: "Dynamic exits report",
  },
  {
    number: "02",
    title: "Context without the cost.",
    label: "Efficient sequence modeling",
    description:
      "Longer context should not require an ever-growing memory footprint. Our work explores gated linear attention and recurrent state updates, with attention to recall quality as well as throughput.",
    detail: "Linear attention / Recurrent state",
    link: `${repository}/blob/main/benchmarks/LONG_CONTEXT_REPORT.md`,
    linkText: "Long-context report",
  },
  {
    number: "03",
    title: "Capability within reach.",
    label: "Hardware-aware learning",
    description:
      "We work across optimizer state, weight precision, and layer streaming to make larger models practical on constrained hardware. The hardware budget is part of the research problem.",
    detail: "Quantization / Streaming / Optimization",
    link: `${repository}/blob/main/benchmarks/LAYER_STREAMING_REPORT.md`,
    linkText: "Layer-streaming report",
  },
];

function Arrow({ diagonal = true }: { diagonal?: boolean }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
      className={`arrow-icon${diagonal ? "" : " arrow-straight"}`}
    >
      <path d="M5 19 19 5M5 5h14v14" stroke="currentColor" strokeWidth="1.5" />
    </svg>
  );
}

function Brand({ footer = false, onNavigate }: { footer?: boolean; onNavigate?: () => void }) {
  return (
    <a
      className={`brand${footer ? " brand-footer" : ""}`}
      href="#top"
      aria-label="Lucid Machines home"
      onClick={onNavigate}
    >
      <Symbol signature className="brand-symbol" />
    </a>
  );
}

function SectionLabel({ number, children }: { number: string; children: React.ReactNode }) {
  return (
    <p className="section-label">
      <span className="label-number">{number}</span>
      {children}
    </p>
  );
}

export default function App() {
  const [menuOpen, setMenuOpen] = useState(false);
  const [activeSection, setActiveSection] = useState("");
  const [activeSystem, setActiveSystem] = useState(0);
  const [selectedOs, setSelectedOs] = useState<PlatformId>("windows");
  const [activeProgram, setActiveProgram] = useState(0);
  const [refracted, setRefracted] = useState(false);
  const [headerScrolled, setHeaderScrolled] = useState(false);
  const [contactPreset, setContactPreset] = useState<ContactPreset | null>(null);
  const [portalTransitioning, setPortalTransitioning] = useState(false);
  const [copiedKey, setCopiedKey] = useState("");
  const [evidenceDisplay, setEvidenceDisplay] = useState("1.52");
  const [evidenceMode, setEvidenceMode] = useState<"triune" | "adamw">("triune");
  const dialog = useRef<HTMLDialogElement>(null);
  const modalTrigger = useRef<HTMLButtonElement>(null);
  const contactTrigger = useRef<HTMLElement | null>(null);
  const mobileTrigger = useRef<HTMLButtonElement>(null);
  const systemTabs = useRef<(HTMLButtonElement | null)[]>([]);
  const heroCompRef = useRef<HTMLDivElement>(null);
  const evidenceRef = useRef<HTMLElement>(null);
  const system = systems[activeSystem];

  const handleCopyText = (key: string, value: string) => {
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      navigator.clipboard.writeText(value).catch(() => {});
    }
    setCopiedKey(key);
    window.setTimeout(() => {
      setCopiedKey((prev) => (prev === key ? "" : prev));
    }, 1800);
  };

  useEffect(() => {
    setSelectedOs(detectClientOs());
  }, []);

  useEffect(() => {
    const updateHeader = () => setHeaderScrolled(window.scrollY > 80);
    updateHeader();
    window.addEventListener("scroll", updateHeader, { passive: true });
    return () => window.removeEventListener("scroll", updateHeader);
  }, []);

  useEffect(() => {
    const rootEl = document.documentElement;
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    if (!reduced) {
      rootEl.classList.add("motion-ready");
    }

    const targets = Array.from(document.querySelectorAll<HTMLElement>("[data-reveal]"));
    const initiallyVisible = targets.filter(
      (el) => el.getBoundingClientRect().top < window.innerHeight * 0.96,
    );
    initiallyVisible.forEach((el) => el.classList.add("is-visible"));
    const revealObserver = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            revealObserver.unobserve(entry.target);
          }
        }
      },
      { threshold: 0.06, rootMargin: "0px 0px -24px 0px" },
    );
    targets.forEach((el) => {
      if (!el.classList.contains("is-visible")) revealObserver.observe(el);
    });

    let rafId = 0;
    const progressBar = document.querySelector<HTMLElement>(".scroll-progress-bar");
    const heroArt = heroCompRef.current?.querySelector<HTMLElement>(".hero-art");
    let curHeroParallax = Math.min(80, window.scrollY * 0.14);
    const parallax = Array.from(document.querySelectorAll<HTMLElement>("[data-parallax]"), el => ({
      el, factor: Number(el.dataset.parallax), offset: 0, target: 0,
    }));

    let needsMeasurement = true;
    let targetHeroParallax = curHeroParallax;
    const measureScroll = () => {
      const scrollY = window.scrollY;
      const height = window.innerHeight;
      const maxScroll = Math.max(1, rootEl.scrollHeight - height);
      const progress = Math.min(1, Math.max(0, scrollY / maxScroll));
      // Batch layout reads before writing transforms. Don't chase the
      // transformed positions of artwork several screens away.
      if (!reduced) {
        for (const item of parallax) {
          const rect = item.el.getBoundingClientRect();
          if (rect.bottom < -160 || rect.top > height + 160) {
            item.target = item.offset;
            continue;
          }
          item.target = (height / 2 - rect.top + item.offset - rect.height / 2) * item.factor;
        }
      }
      progressBar?.style.setProperty("--scroll-progress", progress.toFixed(4));
      targetHeroParallax = Math.min(80, scrollY * 0.14);
    };

    const stepScrollMotion = () => {
      rafId = 0;
      if (needsMeasurement) {
        measureScroll();
        needsMeasurement = false;
      }
      if (reduced) return;

      curHeroParallax += (targetHeroParallax - curHeroParallax) * 0.14;
      heroArt?.style.setProperty("--hero-parallax", `${curHeroParallax.toFixed(1)}px`);

      let active = Math.abs(targetHeroParallax - curHeroParallax) > 0.08;

      for (const item of parallax) {
        if (Math.abs(item.target - item.offset) <= 0.08) continue;
        item.offset += (item.target - item.offset) * 0.12;
        item.el.style.setProperty("--parallax-y", `${item.offset.toFixed(1)}px`);
        active = true;
      }

      if (active) {
        rafId = window.requestAnimationFrame(stepScrollMotion);
      }
    };

    const onScroll = () => {
      needsMeasurement = true;
      if (!rafId) rafId = window.requestAnimationFrame(stepScrollMotion);
    };
    stepScrollMotion();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll, { passive: true });

    return () => {
      rootEl.classList.remove("motion-ready");
      revealObserver.disconnect();
      if (rafId) window.cancelAnimationFrame(rafId);
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
    };
  }, []);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    if (reduced) return;

    const irises = document.querySelectorAll<SVGElement>(".symbol-iris");
    let targetEyeX = 0;
    let targetEyeY = 0;
    let curEyeX = 0;
    let curEyeY = 0;
    let rafId = 0;

    interface SpringItem {
      el: HTMLElement;
      mode: "tilt" | "magnetic";
      tx: number;
      ty: number;
      cx: number;
      cy: number;
      active: boolean;
    }

    const items: SpringItem[] = [];
    document.querySelectorAll<HTMLElement>("[data-tilt]").forEach((el) => {
      items.push({ el, mode: "tilt", tx: 0, ty: 0, cx: 0, cy: 0, active: false });
    });
    document.querySelectorAll<HTMLElement>("[data-magnetic]").forEach((el) => {
      items.push({
        el,
        mode: "magnetic",
        tx: 0,
        ty: 0,
        cx: 0,
        cy: 0,
        active: false,
      });
    });

    const tick = () => {
      rafId = 0;
      let keepGoing = false;

      curEyeX += (targetEyeX - curEyeX) * 0.14;
      curEyeY += (targetEyeY - curEyeY) * 0.14;
      for (const iris of irises) {
        iris.setAttribute("transform", `translate(${(curEyeX * 19).toFixed(1)} ${(curEyeY * 8).toFixed(1)})`);
      }
      if (Math.abs(targetEyeX - curEyeX) > 0.03 || Math.abs(targetEyeY - curEyeY) > 0.03) {
        keepGoing = true;
      }

      for (const item of items) {
        item.cx += (item.tx - item.cx) * 0.16;
        item.cy += (item.ty - item.cy) * 0.16;
        const moving = Math.abs(item.tx - item.cx) > 0.02 || Math.abs(item.ty - item.cy) > 0.02;
        if (moving || item.active) {
          if (item.mode === "tilt") {
            item.el.style.setProperty("--tilt-rx", `${item.cy.toFixed(2)}deg`);
            item.el.style.setProperty("--tilt-ry", `${item.cx.toFixed(2)}deg`);
          } else {
            item.el.style.setProperty("--mag-x", `${item.cx.toFixed(2)}px`);
            item.el.style.setProperty("--mag-y", `${item.cy.toFixed(2)}px`);
          }
        }
        if (moving) keepGoing = true;
      }

      if (keepGoing) {
        rafId = window.requestAnimationFrame(tick);
      }
    };

    const kick = () => {
      if (!rafId) rafId = window.requestAnimationFrame(tick);
    };

    const onWinPointerMove = (ev: PointerEvent) => {
      const w = window.innerWidth || 1;
      const h = window.innerHeight || 1;
      targetEyeX = Math.max(-1, Math.min(1, (ev.clientX / w - 0.5) * 2)) * 3.0;
      targetEyeY = Math.max(-1, Math.min(1, (ev.clientY / h - 0.5) * 2)) * 2.2;
      kick();
    };

    const cleanups: (() => void)[] = [];
    for (const item of items) {
      const onMove = (ev: PointerEvent) => {
        const rect = item.el.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const nx = Math.max(-0.5, Math.min(0.5, (ev.clientX - rect.left) / rect.width - 0.5));
        const ny = Math.max(-0.5, Math.min(0.5, (ev.clientY - rect.top) / rect.height - 0.5));
        item.active = true;
        if (item.mode === "tilt") {
          item.tx = nx * 6.5;
          item.ty = -ny * 6.5;
        } else {
          item.tx = nx * 10;
          item.ty = ny * 10;
        }
        kick();
      };
      const onLeave = () => {
        item.active = false;
        item.tx = 0;
        item.ty = 0;
        kick();
      };
      item.el.addEventListener("pointermove", onMove, { passive: true });
      item.el.addEventListener("pointerleave", onLeave, { passive: true });
      cleanups.push(() => {
        item.el.removeEventListener("pointermove", onMove);
        item.el.removeEventListener("pointerleave", onLeave);
      });
    }

    window.addEventListener("pointermove", onWinPointerMove, { passive: true });
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      window.removeEventListener("pointermove", onWinPointerMove);
      cleanups.forEach((fn) => fn());
    };
  }, []);

  useEffect(() => {
    const heroEl = heroCompRef.current;
    if (!heroEl) return;
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    if (reduced) return;

    let targetX = 0;
    let targetY = 0;
    let curX = 0;
    let curY = 0;
    let rafId = 0;

    const tick = () => {
      curX += (targetX - curX) * 0.09;
      curY += (targetY - curY) * 0.09;
      heroEl.style.setProperty("--mouse-x", `${curX.toFixed(2)}px`);
      heroEl.style.setProperty("--mouse-y", `${curY.toFixed(2)}px`);
      if (Math.abs(targetX - curX) > 0.05 || Math.abs(targetY - curY) > 0.05) {
        rafId = window.requestAnimationFrame(tick);
      } else {
        rafId = 0;
      }
    };

    const onMove = (ev: PointerEvent) => {
      const rect = heroEl.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      targetX = ((ev.clientX - rect.left) / rect.width - 0.5) * 16;
      targetY = ((ev.clientY - rect.top) / rect.height - 0.5) * 10;
      if (!rafId) rafId = window.requestAnimationFrame(tick);
    };

    const onLeave = () => {
      targetX = 0;
      targetY = 0;
      if (!rafId) rafId = window.requestAnimationFrame(tick);
    };

    heroEl.addEventListener("pointermove", onMove, { passive: true });
    heroEl.addEventListener("pointerleave", onLeave, { passive: true });
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      heroEl.removeEventListener("pointermove", onMove);
      heroEl.removeEventListener("pointerleave", onLeave);
    };
  }, []);

  useEffect(() => {
    const sec = evidenceRef.current;
    if (!sec) return;
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    if (reduced) return;
    if (sec.getBoundingClientRect().top < window.innerHeight * 0.9) return;

    let animated = false;
    let rafId = 0;
    const obs = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting && !animated) {
            animated = true;
            obs.disconnect();
            const start = performance.now();
            const duration = 850;
            const step = (now: number) => {
              const t = Math.min(1, (now - start) / duration);
              const eased = 1 - Math.pow(1 - t, 3);
              setEvidenceDisplay((1.52 * eased).toFixed(2));
              if (t < 1) {
                rafId = window.requestAnimationFrame(step);
              } else {
                setEvidenceDisplay("1.52");
              }
            };
            rafId = window.requestAnimationFrame(step);
          }
        }
      },
      { threshold: 0.25 },
    );
    obs.observe(sec);
    return () => {
      obs.disconnect();
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, []);

  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) setActiveSection(entry.target.id);
        }
      },
      { rootMargin: "-15% 0px -65% 0px" },
    );
    document.querySelectorAll("main section[id]").forEach((section) => observer.observe(section));
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!menuOpen) return;
    const dismiss = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setMenuOpen(false);
        mobileTrigger.current?.focus();
      }
    };
    const resize = () => {
      if (window.innerWidth >= 900) setMenuOpen(false);
    };
    document.addEventListener("keydown", dismiss);
    window.addEventListener("resize", resize);
    return () => {
      document.removeEventListener("keydown", dismiss);
      window.removeEventListener("resize", resize);
    };
  }, [menuOpen]);

  useEffect(() => {
    const element = dialog.current;
    if (!element) return;
    const unlock = () => {
      document.body.style.overflow = "";
    };
    element.addEventListener("close", unlock);
    return () => {
      unlock();
      element.removeEventListener("close", unlock);
    };
  }, []);

  const openBrief = () => {
    dialog.current?.showModal();
    document.body.style.overflow = "hidden";
  };

  const openContact = (preset: ContactPreset, trigger?: HTMLElement | null) => {
    contactTrigger.current = trigger ?? null;
    setContactPreset(preset);
  };

  const toggleWorld = () => {
    setRefracted((prev) => !prev);
  };

  const navItems = [
    { href: "junkie", text: "The model" },
    { href: "systems", text: "Our systems" },
    { href: "downloads", text: "Downloads" },
    { href: "research", text: "Research" },
    { href: "company", text: "The company" },
  ];

  return (
    <>
      <div className="scroll-progress-bar" aria-hidden="true" />
      <a className="skip-link" href="#main">
        Skip to content
      </a>

      <header className={`site-header${headerScrolled ? " is-scrolled" : ""}`}>
        <div className="header-inner">
          <Brand />
          <nav className="desktop-nav" aria-label="Main navigation">
            {navItems.map((item) => (
              <a
                key={item.href}
                href={`#${item.href}`}
                className={activeSection === item.href ? "is-active" : ""}
                aria-current={activeSection === item.href ? "location" : undefined}
              >
                {item.text}
              </a>
            ))}
          </nav>
          <a className="header-source" href={repository} target="_blank" rel="noreferrer">
            Open source <Arrow />
          </a>
          <button
            ref={mobileTrigger}
            className={`mobile-toggle${menuOpen ? " is-open" : ""}`}
            type="button"
            aria-label={menuOpen ? "Close navigation" : "Open navigation"}
            aria-expanded={menuOpen}
            aria-controls="mobile-navigation"
            onClick={() => setMenuOpen(!menuOpen)}
          >
            <span />
            <span />
          </button>
        </div>
        {menuOpen && (
          <nav id="mobile-navigation" className="mobile-nav" aria-label="Mobile navigation">
            {navItems.map((item, index) => (
              <a key={item.href} href={`#${item.href}`} onClick={() => setMenuOpen(false)}>
                <span>0{index + 1}</span>
                {item.text}
                <Arrow />
              </a>
            ))}
            <a
              href={repository}
              target="_blank"
              rel="noreferrer"
              onClick={() => setMenuOpen(false)}
            >
              <span>↗</span>
              Open source
              <Arrow />
            </a>
          </nav>
        )}
      </header>

      <main id="main">
        <section id="top" className="hero-section is-entered">
          <div className="hero-overline page-gutter">
            <p>
              <span className="status-dot" /> Independent artificial intelligence research
            </p>
            <span className="hero-edition">Independent minds. Fundamental progress.</span>
          </div>

          <div
            ref={heroCompRef}
            className={`hero-composition${refracted ? " is-refracted" : ""}${portalTransitioning ? " is-portal-transitioning" : ""}`}
          >
            <div className="hero-art">
              <img
                className="dream-world world-one"
                src="/dream-desert.webp"
                alt="A surreal painted desert with a monumental doorway opening onto an ocean, a levitating sun, and an impossible staircase"
                aria-hidden={refracted}
                fetchPriority="high"
                width="1536"
                height="864"
              />
              <img
                className="dream-world world-two"
                src="/dream-sky.webp"
                alt="A painterly dreamscape with an arch in the sky, clouds, and a staircase ascending from an ocean"
                aria-hidden={!refracted}
                width="1536"
                height="864"
              />
              <HeroCanvas refracted={refracted} onTransitioningChange={setPortalTransitioning} />
              <div className="atmospheric-veil" aria-hidden="true" />
            </div>
            <button
              type="button"
              className={`hero-gate-hotspot${refracted ? " is-sky-arch" : ""}`}
              aria-label={
                refracted
                  ? "Return through the stone arch to the desert"
                  : "Step through the desert portal"
              }
              onClick={toggleWorld}
            >
              <span>{refracted ? "Return to the desert" : "Step through portal"}</span>
            </button>
            <div className="hero-copy">
              <h1>
                Intelligence,
                <br />
                <em>in a new light.</em>
              </h1>
              <div className="hero-introduction" data-tilt="">
                <span className="note-heading">Research, from first principles.</span>
                <p>
                  We build local-first AI architectures and the systems that make them run on consumer GPUs.
                  Fundamental research, from first principles to real machines.
                </p>
                <a href="#research" className="inline-link">
                  Explore our research <Arrow />
                </a>
              </div>
            </div>
            <a
              className="dream-seal"
              data-magnetic=""
              href="#junkie"
              aria-label="Discover Junkie, our flagship research model"
            >
              <svg viewBox="0 0 140 140" aria-hidden="true">
                <defs>
                  <path id="seal-circle" d="M70 15a55 55 0 1 1-.1 0" />
                </defs>
                <circle cx="70" cy="70" r="67" fill="none" stroke="currentColor" strokeWidth=".7" />
                <text>
                  <textPath href="#seal-circle" textLength="343">
                    LUCID MACHINES · INDEPENDENT RESEARCH ·{" "}
                  </textPath>
                </text>
              </svg>
              <Symbol className="seal-eye" />
              <span>Discover Junkie</span>
            </a>
            <button
              type="button"
              className="perspective-control"
              data-magnetic=""
              aria-pressed={refracted}
              onClick={toggleWorld}
            >
              <span className="perspective-icon" aria-hidden="true">
                <i />
                <i />
              </span>
              Change view
              <span>{refracted ? "II" : "I"}</span>
            </button>
            <span className="hero-art-caption">
              Surreal studies, no. {refracted ? "02" : "01"}{" "}
              <button type="button" className="hero-gate-inline-trigger" onClick={toggleWorld}>
                &middot; {refracted ? "Return to desert" : "Step through portal"}
              </button>
            </span>
          </div>

          <a className="announcement page-gutter" href="#junkie">
            <span className="announcement-label">
              <span className="status-dot" /> v1.1.1 released
            </span>
            <span>
              Junkie v5: 2.35B NVFP4 MoE resident on one 8 GB RTX 5070 — evaluation in progress.
            </span>
            <span className="announcement-action">
              Meet Junkie <Arrow />
            </span>
          </a>
        </section>

        <section id="junkie" className="model-section">
          <div className="model-top page-gutter">
            <SectionLabel number="01">The research model</SectionLabel>
            <span className="model-status">
              <i /> 2.35B NVFP4 MoE · Evaluation in progress
            </span>
          </div>
          <div className="model-gallery page-gutter">
            <div className="model-content" data-reveal="">
              <div className="model-heading">
                <span className="model-preface">Research model</span>
                <h2>
                  Junkie<span>01</span>
                </h2>
                <p>
                  Our flagship model
                  <br />
                  family, code in the open.
                </p>
              </div>
              <div className="model-description">
                <p>
                  Looped Split-Plasticity MoE trained on a single 8 GB RTX 5070 (SM120). A
                  controlled 5M-token equal-FLOPs ablation beat matched Plain-GLA (1.7260 vs.
                  1.7399 BPB) and Dense SDPA (1.9114 BPB). The 2.35B v5 run fits 640 NVFP4 experts
                  resident in ~6.9 GB (dense-core CPT 3.4140 val loss; MoE co-adaptation 3.4289;
                  separate assistant-masked SFT 1.7526). Full downstream and 50M–100M ablations are
                  in progress; v1.1.1 ships code only (no trained Junkie weights).
                </p>
                <button
                  ref={modalTrigger}
                  className="light-button"
                  data-magnetic=""
                  type="button"
                  onClick={openBrief}
                >
                  Read the model brief <Arrow />
                </button>
              </div>
            </div>
            <figure className="model-visual" data-parallax="0.06" data-reveal="" data-tilt="">
              <span className="frame-outline" aria-hidden="true" />
              <span className="paper-moon" aria-hidden="true" />
              <div className="model-art-mat">
                <img
                  src="/dream-mind.webp"
                  loading="lazy"
                  decoding="async"
                  width="1024"
                  height="1280"
                  alt="A surreal marble head with floating sections, clouds, and a sun, resting on an impossible staircase"
                />
              </div>
              <figcaption>
                <span>Form & possibility</span>
                <em>Original visual study, II.</em>
              </figcaption>
            </figure>
          </div>
          <div className="model-bottom page-gutter">
            <span>Capability is a model problem.</span>
            <span>
              Making it useful is a systems problem. <span aria-hidden="true">↓</span>
            </span>
          </div>
        </section>

        <section id="systems" className="systems-section section-space page-gutter">
          <SectionLabel number="02">The work beneath the work</SectionLabel>
          <div className="section-heading systems-heading" data-reveal="">
            <h2>
              Research is only
              <br />
              <em>
                the beginning<span className="blue-period">.</span>
              </em>
            </h2>
            <p>
              We build the entire path from an idea to a working model. These are the tools and
              systems we’re building along the way.
            </p>
          </div>

          <div className="system-explorer" data-reveal="">
            <div className="system-selector">
              <div
                className="system-tabs"
                role="tablist"
                aria-label="Explore our systems"
                aria-orientation="vertical"
              >
                {systems.map((item, index) => (
                  <button
                    key={item.name}
                    ref={(element) => {
                      systemTabs.current[index] = element;
                    }}
                    id={`system-tab-${index}`}
                    type="button"
                    role="tab"
                    aria-selected={activeSystem === index}
                    aria-controls={`system-panel-${index}`}
                    tabIndex={activeSystem === index ? 0 : -1}
                    className={activeSystem === index ? "is-selected" : ""}
                    onClick={() => setActiveSystem(index)}
                    onKeyDown={(event) => {
                      let next = index;
                      if (event.key === "ArrowDown" || event.key === "ArrowRight")
                        next = (index + 1) % systems.length;
                      else if (event.key === "ArrowUp" || event.key === "ArrowLeft")
                        next = (index - 1 + systems.length) % systems.length;
                      else if (event.key === "Home") next = 0;
                      else if (event.key === "End") next = systems.length - 1;
                      else return;
                      event.preventDefault();
                      setActiveSystem(next);
                      systemTabs.current[next]?.focus();
                    }}
                  >
                    <span className="tab-number">0{index + 1}</span>
                    <span>
                      {item.name}
                      <small>{item.category}</small>
                    </span>
                    <Arrow />
                  </button>
                ))}
              </div>
              <div className="system-summary" key={activeSystem}>
                <p>{system.description}</p>
                <a className="inline-link" href={system.link} target="_blank" rel="noreferrer">
                  {system.action} <Arrow />
                </a>
              </div>
            </div>
            {systems.map((item, index) => (
              <div
                key={item.name}
                id={`system-panel-${index}`}
                role="tabpanel"
                aria-labelledby={`system-tab-${index}`}
                hidden={activeSystem !== index}
                tabIndex={0}
                className="system-panel"
              >
                <div className="system-panel-top">
                  <span>Lucid / {item.name}</span>
                  <span>Architecture study 0{index + 1}</span>
                </div>
                <div className="system-drawing">
                  <SystemDrawing type={index} active={activeSystem === index} />
                </div>
                <div className="system-features">
                  {item.features.map((feature) => (
                    <span key={feature}>{feature}</span>
                  ))}
                </div>
                <div className="system-command">
                  <span aria-hidden="true">$</span>
                  <code>{item.command}</code>
                  <a
                    className="system-command-link"
                    href={repository}
                    target="_blank"
                    rel="noreferrer"
                  >
                    Open source <Arrow />
                  </a>
                </div>
              </div>
            ))}
          </div>
          <div className="systems-footnote">
            <span>
              Lucid Machines {releaseManifest.tag} — Triune, CentroidSteer, Polysom Studio &amp; Polysom KCX (kcx).
            </span>
            <div className="systems-footnote-links">
              <a href="#downloads" className="systems-downloads-jump">
                Install &amp; checksums <span aria-hidden="true">&darr;</span>
              </a>
              <a href={releaseTag} target="_blank" rel="noreferrer">
                GitHub {releaseManifest.tag} release <Arrow />
              </a>
            </div>
          </div>
        </section>

        <section
          id="downloads"
          className="downloads-section section-space page-gutter"
          aria-labelledby="downloads-title"
        >
          <SectionLabel number="02 · B">Distribution &amp; verification</SectionLabel>
          <div className="section-heading downloads-heading" data-reveal="">
            <h2 id="downloads-title">
              Run Lucid Machines
              <br />
              <em>
                on your machine<span className="blue-period">.</span>
              </em>
            </h2>
            <div className="downloads-heading-meta">
              <p>
                Polysom Studio &amp; <code>kcx</code> CLI {releaseManifest.tag} binaries, wheel, bootstrap scripts,
                and SHA-256 verification digests.
              </p>
              <div className="os-switcher" role="group" aria-label="Target operating system">
                {(["windows", "macos", "linux"] as const).map((osId) => (
                  <button
                    key={osId}
                    type="button"
                    aria-pressed={selectedOs === osId}
                    className={`os-switch-btn${selectedOs === osId ? " is-active" : ""}`}
                    onClick={() => setSelectedOs(osId)}
                  >
                    {osId === "windows" ? "Windows" : osId === "macos" ? "macOS" : "Linux"}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="release-distro-bar" data-reveal="">
            {selectedOs === "windows" && (
              <div className="release-os-panel">
                <div className="release-primary-actions">
                  {windowsInstaller && (
                    <a
                      className="release-cta-link"
                      href={`${releaseDownloadBase}/${windowsInstaller.filename}`}
                      target="_blank"
                      rel="noreferrer"
                    >
                      Install or update Windows Studio <Arrow />
                    </a>
                  )}
                  <a
                    className="release-cta-link secondary"
                    href={`${releaseDownloadBase}/${windowsPortable.filename}`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    Download Windows portable bundle <Arrow />
                  </a>
                </div>
                <p className="release-smartscreen-note">
                  {releaseManifest.tag} Windows builds are not code-signed yet; free SignPath Foundation
                  signing and a Microsoft Store MSIX package are planned for v1.2.0. Until then
                  SmartScreen may warn. Extract the portable ZIP to a user-writable folder, use
                  the included launcher, and verify the SHA-256 digest against{" "}
                  <a
                    href={`${releaseDownloadBase}/${releaseManifest.checksumFilename}`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    {releaseManifest.checksumFilename}
                  </a>
                  . Only continue when the published digest matches the file you downloaded.
                </p>
                <div className="release-cmd-wrap">
                  <pre className="release-cmd-block">
                    <code>
                      {windowsInstaller
                        ? `Get-FileHash .\\${windowsInstaller.filename} -Algorithm SHA256\nGet-FileHash .\\${windowsPortable.filename} -Algorithm SHA256`
                        : `Get-FileHash .\\${windowsPortable.filename} -Algorithm SHA256`}
                    </code>
                  </pre>
                  <button
                    type="button"
                    className="copy-cmd-btn"
                    onClick={() =>
                      handleCopyText(
                        "cmd-windows",
                        windowsInstaller
                          ? `Get-FileHash .\\${windowsInstaller.filename} -Algorithm SHA256\nGet-FileHash .\\${windowsPortable.filename} -Algorithm SHA256`
                          : `Get-FileHash .\\${windowsPortable.filename} -Algorithm SHA256`,
                      )
                    }
                  >
                    {copiedKey === "cmd-windows" ? "Copied" : "Copy"}
                  </button>
                </div>
              </div>
            )}

            {selectedOs === "macos" && (
              <div className="release-os-panel">
                <div className="release-primary-actions">
                  <a
                    className="release-cta-link"
                    href={`${releaseDownloadBase}/${macosBundle.filename}`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    Download macOS Apple Silicon bundle <Arrow />
                  </a>
                  <a
                    className="release-cta-link secondary"
                    href={releaseInstallerScript}
                    target="_blank"
                    rel="noreferrer"
                  >
                    install_studio.sh (macOS Bootstrap) <Arrow />
                  </a>
                  <a
                    className="release-cta-link secondary"
                    href={`${releaseDownloadBase}/${pythonWheel.filename}`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    {pythonWheel.filename} <Arrow />
                  </a>
                </div>
                <p className="release-smartscreen-note">
                  macOS builds are not notarized; Gatekeeper may require right-click &gt; Open or
                  clearing the quarantine flag on the extracted app. Alternatively install the
                  Python wheel in a fresh environment. Verify every download against{" "}
                  <a
                    href={`${releaseDownloadBase}/${releaseManifest.checksumFilename}`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    {releaseManifest.checksumFilename}
                  </a>
                  .
                </p>
                <div className="release-cmd-wrap">
                  <pre className="release-cmd-block">
                    <code>
                      {`shasum -a 256 ${pythonWheel.filename}\npython3 -m pip install ./${pythonWheel.filename}\nkcx studio`}
                    </code>
                  </pre>
                  <button
                    type="button"
                    className="copy-cmd-btn"
                    onClick={() =>
                      handleCopyText(
                        "cmd-macos",
                        `shasum -a 256 ${pythonWheel.filename}\npython3 -m pip install ./${pythonWheel.filename}\nkcx studio`,
                      )
                    }
                  >
                    {copiedKey === "cmd-macos" ? "Copied" : "Copy"}
                  </button>
                </div>
              </div>
            )}

            {selectedOs === "linux" && (
              <div className="release-os-panel">
                <div className="release-primary-actions">
                  <a
                    className="release-cta-link"
                    href={`${releaseDownloadBase}/${linuxBundle.filename}`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    Download Linux x86-64 bundle <Arrow />
                  </a>
                  <a
                    className="release-cta-link secondary"
                    href={releaseInstallerScript}
                    target="_blank"
                    rel="noreferrer"
                  >
                    install_studio.sh (Linux / CUDA) <Arrow />
                  </a>
                  <a
                    className="release-cta-link secondary"
                    href={`${releaseDownloadBase}/${pythonWheel.filename}`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    {pythonWheel.filename} <Arrow />
                  </a>
                </div>
                <p className="release-smartscreen-note">
                  Extract the portable Linux AppDir bundle, run the installer script, or install
                  the Python wheel directly. Linux builds are also unsigned; verify integrity
                  against{" "}
                  <a
                    href={`${releaseDownloadBase}/${releaseManifest.checksumFilename}`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    {releaseManifest.checksumFilename}
                  </a>{" "}
                  with <code>sha256sum -c {releaseManifest.checksumFilename}</code> before
                  launching.
                </p>
                <div className="release-cmd-wrap">
                  <pre className="release-cmd-block">
                    <code>
                      {`sha256sum ${pythonWheel.filename}\npython3 -m pip install ./${pythonWheel.filename}\nkcx studio`}
                    </code>
                  </pre>
                  <button
                    type="button"
                    className="copy-cmd-btn"
                    onClick={() =>
                      handleCopyText(
                        "cmd-linux",
                        `sha256sum ${pythonWheel.filename}\npython3 -m pip install ./${pythonWheel.filename}\nkcx studio`,
                      )
                    }
                  >
                    {copiedKey === "cmd-linux" ? "Copied" : "Copy"}
                  </button>
                </div>
              </div>
            )}

            <details style={{ marginTop: "16px" }}>
              <summary
                style={{
                  cursor: "pointer",
                  fontSize: "13px",
                  fontWeight: 600,
                  color: "var(--muted)",
                  userSelect: "none",
                  padding: "8px 0",
                }}
              >
                SHA-256 checksums &amp; other {selectedOs === "windows" ? "Windows" : selectedOs === "macos" ? "macOS" : "Linux"} / Python packages ({releaseManifest.tag})
              </summary>
              <div className="release-checksums-grid" style={{ marginTop: "10px" }}>
                {releaseArtifacts
                  .filter((art) => !art.filename.endsWith(".pdf") && (art.os === selectedOs || art.os === "all"))
                  .map((art) => (
                    <a
                      key={art.filename}
                      className="release-checksum-item"
                      href={`${releaseDownloadBase}/${art.filename}`}
                      target="_blank"
                      rel="noreferrer"
                    >
                      <span className="checksum-name">{art.filename}</span>
                      <span className="checksum-meta">{art.label}</span>
                      <code className="checksum-hash">{art.sha256}</code>
                    </a>
                  ))}
              </div>
            </details>
          </div>
        </section>

        <section
          ref={evidenceRef}
          id="evidence"
          className="evidence-section page-gutter"
          aria-labelledby="evidence-title"
        >
          <div className="evidence-heading" data-reveal="">
            <p className="eyebrow">Research in practice</p>
            <h2 id="evidence-title">
              Ambitious models.
              <br />
              <em>Smaller footprint.</em>
            </h2>
          </div>
          <div className="evidence-measurement">
            <div className="measurement-number">
              {evidenceDisplay}
              <span>B</span>
            </div>
            <p>
              parameters trained within an
              <br />
              <strong>8 GB consumer GPU.</strong>
            </p>
            <div
              className="evidence-meter"
              aria-label="Memory footprint comparison for 1.52B training"
            >
              <div
                className="evidence-meter-tabs"
                role="group"
                aria-label="Training optimizer mode"
              >
                <button
                  type="button"
                  className={`evidence-mode-btn${evidenceMode === "triune" ? " is-active" : ""}`}
                  aria-pressed={evidenceMode === "triune"}
                  onClick={() => setEvidenceMode("triune")}
                >
                  Triune + Streaming (3.13 GiB)
                </button>
                <button
                  type="button"
                  className={`evidence-mode-btn${evidenceMode === "adamw" ? " is-active" : ""}`}
                  aria-pressed={evidenceMode === "adamw"}
                  onClick={() => setEvidenceMode("adamw")}
                >
                  Standard AdamW (24.4 GiB)
                </button>
              </div>
              <div className="evidence-meter-track">
                {evidenceMode === "triune" ? (
                  <>
                    <div
                      className="evidence-seg seg-weights"
                      style={{ width: "21%" }}
                      title="Weights 1.68 GiB"
                    />
                    <div
                      className="evidence-seg seg-opt"
                      style={{ width: "5.2%" }}
                      title="CentroidSteer 0.42 GiB"
                    />
                    <div
                      className="evidence-seg seg-act"
                      style={{ width: "12.9%" }}
                      title="Activations 1.03 GiB"
                    />
                  </>
                ) : (
                  <div className="evidence-seg seg-oom" style={{ width: "100%" }} />
                )}
              </div>
              <div className="evidence-meter-readout">
                {evidenceMode === "triune" ? (
                  <>
                    <span>WEIGHTS 1.68 &middot; OPT 0.42 &middot; ACT 1.03</span>
                    <strong>3.13 / 8.0 GiB (FITS 8 GB GPU)</strong>
                  </>
                ) : (
                  <>
                    <span>OPTIMIZER STATE + UNSTREAMED LAYERS</span>
                    <strong className="is-oom">
                      24.4 / 8.0 GiB (OOM &middot; 3.05&times; LIMIT)
                    </strong>
                  </>
                )}
              </div>
            </div>
            <a
              href={`${repository}/blob/main/benchmarks/LAYER_STREAMING_REPORT.md`}
              target="_blank"
              rel="noreferrer"
            >
              Read the layer-streaming benchmark <Arrow />
            </a>
            <span className="evidence-caveat">
              Reported Triune configuration. See methodology and hardware details.
            </span>
          </div>
          <div className="evidence-stair" aria-hidden="true" data-parallax="0.05">
            <SurrealStudy type={0} />
          </div>
        </section>

        <section id="research" className="research-section section-space page-gutter">
          <SectionLabel number="03">Open questions. Concrete work.</SectionLabel>
          <div className="section-heading research-heading" data-reveal="">
            <h2>
              Not just larger.
              <br />
              <em>Fundamentally better.</em>
            </h2>
            <a
              className="inline-link"
              href={`${repository}/tree/main/papers`}
              target="_blank"
              rel="noreferrer"
            >
              Papers & technical reports <Arrow />
            </a>
          </div>
          <div className="research-layout" data-reveal="">
            <div
              className={`research-plate plate-${activeProgram}`}
              aria-hidden="true"
              data-tilt=""
            >
              <div className="plate-meta">
                <span>Studies in possibility</span>
                <span>No. 0{activeProgram + 1}</span>
              </div>
              <div key={activeProgram} className="research-plate-stage">
                <SurrealStudy type={activeProgram} />
              </div>
              <div className="plate-footer">
                <span>{programs[activeProgram].label}</span>
                <span>0{activeProgram + 1} / 03</span>
              </div>
            </div>
            <div className="research-programs">
              {programs.map((program, index) => {
                const isOpen = activeProgram === index;
                return (
                  <article
                    key={program.number}
                    className={`research-program${isOpen ? " is-expanded" : ""}`}
                  >
                    <h3>
                      <button
                        type="button"
                        id={`program-trigger-${index}`}
                        aria-expanded={isOpen}
                        aria-controls={`program-body-${index}`}
                        onClick={() => setActiveProgram(index)}
                      >
                        <span className="program-number">{program.number}</span>
                        <span>{program.title}</span>
                        <span className="program-toggle" aria-hidden="true">
                          <i />
                          <i />
                        </span>
                      </button>
                    </h3>
                    <div
                      id={`program-body-${index}`}
                      role="region"
                      aria-labelledby={`program-trigger-${index}`}
                      aria-hidden={!isOpen}
                      inert={!isOpen ? true : undefined}
                      className={`program-body-wrap${isOpen ? " is-open" : ""}`}
                    >
                      <div className="program-body">
                        <span className="eyebrow">{program.label}</span>
                        <p>{program.description}</p>
                        <span className="program-detail">{program.detail}</span>
                        <a
                          className="inline-link"
                          href={program.link}
                          target="_blank"
                          rel="noreferrer"
                        >
                          {program.linkText}
                          <Arrow />
                        </a>
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          </div>

          <div className="research-papers-block">
            <div className="research-papers-header">
              <span className="eyebrow">Selected preprints &middot; CC BY 4.0</span>
            </div>
            <div className="paper-cards-grid">
              {researchPapers.map((paper) => (
                <article key={paper.id} className="paper-card" data-reveal="">
                  <div className="paper-card-top">
                    <span className="eyebrow">{paper.number}</span>
                    <button
                      type="button"
                      className="paper-contact-link"
                      onClick={(event) => {
                        const paperName =
                          paper.id === "centroidsteer" ? "CentroidSteer" : "Triune Architecture";
                        openContact(
                          {
                            channel: "founder",
                            context: `${paper.number} — ${paperName}`,
                            subject: `Inquiry regarding ${paper.number}: ${paperName}`,
                          },
                          event.currentTarget,
                        );
                      }}
                    >
                      {paper.contact}
                    </button>
                  </div>
                  <h3>{paper.title}</h3>
                  <p>{paper.summary}</p>
                  <div className="paper-card-links">
                    <a
                      className="release-cta-link"
                      href={paper.pdfHref}
                      target="_blank"
                      rel="noreferrer"
                    >
                      Read PDF <Arrow />
                    </a>
                    <a
                      className="inline-link"
                      href={paper.sourceHref}
                      target="_blank"
                      rel="noreferrer"
                    >
                      LaTeX &amp; benchmarks <Arrow />
                    </a>
                    <button
                      type="button"
                      className="copy-bibtex-btn"
                      onClick={() => handleCopyText(`bib-${paper.id}`, paper.bibtex)}
                    >
                      {copiedKey === `bib-${paper.id}` ? "Copied BibTeX" : "Copy BibTeX"}
                    </button>
                  </div>
                  <pre className="bibtex-block">
                    <code>{paper.bibtex}</code>
                  </pre>
                </article>
              ))}
            </div>
          </div>
        </section>

        <section id="company" className="company-section section-space page-gutter">
          <SectionLabel number="04">Lucid Machines</SectionLabel>
          <div className="company-layout">
            <div className="company-art" aria-hidden="true" data-reveal="">
              <div className="company-portal" data-parallax="0.05" data-tilt="">
                <img src="/dream-sky.webp" width="1536" height="864" alt="" loading="lazy" decoding="async" />
              </div>
              <Symbol className="company-symbol" />
              <span>Independent by nature.</span>
            </div>
            <div className="company-copy" data-reveal="">
              <h2>
                A research company.
                <br />
                <em>A different perspective.</em>
              </h2>
              <p>
                Lucid Machines works across model architecture, optimization, and the systems that
                connect them. We believe progress comes from questioning the whole stack, not just
                scaling one part of it.
              </p>
              <p>
                Our work is grounded in experiments, open implementations, and a straightforward
                question: what would make intelligence genuinely more useful?
              </p>
              <a href={repository} className="inline-link" target="_blank" rel="noreferrer">
                Get to know our work <Arrow />
              </a>
              <div className="company-contact-row">
                <button
                  type="button"
                  className="contact-trigger-link"
                  onClick={(event) => openContact({ channel: "general" }, event.currentTarget)}
                >
                  contact@lucidmachines.co
                </button>
                <span>&middot;</span>
                <button
                  type="button"
                  className="contact-trigger-link"
                  onClick={(event) => openContact({ channel: "founder" }, event.currentTarget)}
                >
                  founder@lucidmachines.co
                </button>
              </div>
            </div>
          </div>
          <div className="company-principles" data-reveal="">
            <span>
              <b>01</b> Independent thinking
            </span>
            <span>
              <b>02</b> Open methods
            </span>
            <span>
              <b>03</b> Systems-level progress
            </span>
          </div>
        </section>
      </main>

      <footer className="site-footer page-gutter">
        <div className="footer-top">
          <div>
            <p className="eyebrow">The work continues</p>
            <h2>
              Stay close to
              <br />
              <em>what comes next.</em>
            </h2>
          </div>
          <a
            className="footer-follow"
            data-magnetic=""
            href={repository}
            target="_blank"
            rel="noreferrer"
          >
            Follow our research{" "}
            <span>
              <Arrow />
            </span>
          </a>
        </div>
        <div className="footer-navigation">
          <Brand footer />
          <nav aria-label="Footer navigation">
            {navItems.map((item) => (
              <a key={item.href} href={`#${item.href}`}>
                {item.text}
              </a>
            ))}
          </nav>
          <a href="#top" className="back-top">
            Back to top <Arrow />
          </a>
        </div>
        <div className="footer-wordmark" aria-hidden="true">
          <span>lucid</span>
          <em>machines</em>
          <Symbol />
        </div>
        <div className="footer-bottom">
          <span suppressHydrationWarning>&copy; {new Date().getFullYear()} Lucid Machines</span>
          <span>
            <button
              type="button"
              className="contact-trigger-link"
              onClick={(event) => openContact({ channel: "general" }, event.currentTarget)}
            >
              contact@lucidmachines.co
            </button>{" "}
            &middot;{" "}
            <button
              type="button"
              className="contact-trigger-link"
              onClick={(event) => openContact({ channel: "founder" }, event.currentTarget)}
            >
              founder@lucidmachines.co
            </button>
          </span>
          <span>Independent artificial intelligence research &middot; Clarity, by design.</span>
        </div>
      </footer>

      <dialog
        className="model-dialog"
        ref={dialog}
        aria-labelledby="model-dialog-title"
        onClick={(event) => {
          if (event.target === event.currentTarget) dialog.current?.close();
        }}
      >
        <div className="dialog-content">
          <div className="dialog-header">
            <Brand onNavigate={() => dialog.current?.close()} />
            <button
              type="button"
              className="dialog-close"
              aria-label="Close model brief"
              onClick={() => dialog.current?.close()}
            >
              <span />
              <span />
            </button>
          </div>
          <p className="eyebrow">Research model / Junkie v5 campaign</p>
          <h2 id="model-dialog-title">
            Junkie<span>Model brief</span>
          </h2>
          <p className="dialog-intro">
            Looped Split-Plasticity MoE trained on consumer Blackwell 8 GB VRAM.
          </p>
          <p>
            Junkie v5 trains a full 2.35B NVFP4 Mixture-of-Experts (293.5M dense core +
            2,015.2M routed experts across 640 experts) resident on one 8 GB RTX 5070: dense-core
            CPT, NVFP4 MoE co-adaptation, balanced chat/copy/TIR SFT with pointer-copy
            supervision, and self-play RLVR. Earlier v2 work established the 500M 10k-step base
            (28.23 PPL), conformal CALM+JEV exits and the 500M to 1.57B upcycle.
          </p>
          <dl>
            <div>
              <dt>Current stage</dt>
              <dd>
                5M-token equal-FLOPs ablation passed (1.7260 vs. 1.7399 GLA / 1.9114 Dense SDPA);
                50M–100M scaling, zeroed-expert check, and full downstream eval pending
              </dd>
            </div>
            <div>
              <dt>Technical foundation</dt>
              <dd>
                Junkie v5 Looped MoE · CentroidSteer + Muon · NVFP4 + LayerStreamingEngine ·
                Polysom Hub / KCX
              </dd>
            </div>
            <div>
              <dt>Release information</dt>
              <dd>
                v1.1.1 (Dec 2026) is open source and unsigned; no trained weights included.
                v1.2.0 plans SignPath signing, Store MSIX, PyPI and winget.
              </dd>
            </div>
          </dl>
          <p className="dialog-note">
            Architecture details, evaluation results, and availability will be shared as the
            research progresses.
          </p>
          <a
            className="primary-button"
            href={`${repository}/blob/main/docs/ROADMAP.md`}
            target="_blank"
            rel="noreferrer"
          >
            Read the live roadmap <Arrow />
          </a>
        </div>
      </dialog>

      <ContactModal
        preset={contactPreset}
        returnFocusTo={contactTrigger.current}
        onClose={() => setContactPreset(null)}
      />
    </>
  );
}
