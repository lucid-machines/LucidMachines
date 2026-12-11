import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";
import { GET, handleContactRequest, POST, resetRateLimitForTests } from "../api/contact.ts";

const validPayload = {
  channel: "general",
  name: "Ada Lovelace",
  email: "ada@example.org",
  subject: "Triune question",
  message: "Hello! Could you share more details on the Triune release?",
};

afterEach(() => {
  resetRateLimitForTests();
});

describe("contact API handler", () => {
  it("silently accepts honeypot submissions without calling Resend", async () => {
    let fetchCalled = false;
    const result = await handleContactRequest(
      {
        ...validPayload,
        website: "https://spam.example",
      },
      {
        env: { RESEND_API_KEY: "re_test_key" },
        fetchImpl: async () => {
          fetchCalled = true;
          throw new Error("should not be called");
        },
      },
    );

    assert.equal(result.status, 200);
    assert.deepEqual(result.body, { ok: true });
    assert.equal(fetchCalled, false);
  });

  it("rejects invalid channel, invalid email, short message, and empty name with 400", async () => {
    const cases = [
      { ...validPayload, channel: "sales" },
      { ...validPayload, email: "not-an-email" },
      { ...validPayload, message: "too short" },
      { ...validPayload, name: "   " },
    ];

    for (const payload of cases) {
      const result = await handleContactRequest(payload, {
        env: { RESEND_API_KEY: "re_test_key" },
        clientIp: "10.0.0.1",
      });
      assert.equal(result.status, 400);
      assert.equal(typeof result.body.error, "string");
    }
  });

  it("returns 503 when RESEND_API_KEY is missing", async () => {
    const result = await handleContactRequest(validPayload, {
      env: {},
      clientIp: "10.0.0.2",
    });

    assert.equal(result.status, 503);
    assert.match(String(result.body.error), /not configured/i);
  });

  it("posts sanitized and HTML-escaped general inquiries to Resend", async () => {
    let capturedUrl = "";
    let capturedInit = null;

    const result = await handleContactRequest(
      {
        ...validPayload,
        name: "Ada\r\nLovelace",
        subject: "Hello\nBcc: evil@attacker.test",
        message: "Line 1 <script>alert(1)</script>\nLine 2 & more.",
      },
      {
        env: {
          RESEND_API_KEY: "re_secret_123",
          RESEND_FROM_EMAIL: "Lucid Machines <noreply@lucidmachines.co>",
        },
        clientIp: "10.0.0.3",
        fetchImpl: async (url, init) => {
          capturedUrl = String(url);
          capturedInit = init;
          return new Response(JSON.stringify({ id: "email_123" }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        },
      },
    );

    assert.equal(result.status, 200);
    assert.deepEqual(result.body, {
      ok: true,
      id: "email_123",
      recipient: "contact@lucidmachines.co",
    });
    assert.equal(capturedUrl, "https://api.resend.com/emails");
    assert.equal(capturedInit.method, "POST");
    assert.equal(capturedInit.headers.Authorization, "Bearer re_secret_123");

    const sentBody = JSON.parse(capturedInit.body);
    assert.equal(sentBody.from, "Lucid Machines <noreply@lucidmachines.co>");
    assert.deepEqual(sentBody.to, ["contact@lucidmachines.co"]);
    assert.equal(sentBody.reply_to, "ada@example.org");
    assert.equal(
      sentBody.subject,
      "[Lucid Machines — General & Support] Hello Bcc: evil@attacker.test",
    );
    assert.equal(sentBody.subject.includes("\n"), false);
    assert.equal(sentBody.subject.includes("\r"), false);
    assert.ok(sentBody.html.includes("&lt;script&gt;alert(1)&lt;/script&gt;"));
    assert.ok(sentBody.html.includes("Line 2 &amp; more."));
    assert.ok(sentBody.html.includes("<br />"));
  });

  it("routes founder inquiries with paper context to founder@lucidmachines.co", async () => {
    let sentBody = null;

    const result = await handleContactRequest(
      {
        channel: "founder",
        name: "Grace Hopper",
        email: "grace@example.org",
        subject: "Inquiry regarding Paper 01: CentroidSteer",
        context: "Paper 01 — CentroidSteer",
        message: "Question on the sCholQR2 retraction benchmark parameters.",
      },
      {
        env: { RESEND_API_KEY: "re_secret_123" },
        clientIp: "10.0.0.4",
        fetchImpl: async (_url, init) => {
          sentBody = JSON.parse(init.body);
          return new Response(JSON.stringify({ id: "email_456" }), { status: 200 });
        },
      },
    );

    assert.equal(result.status, 200);
    assert.equal(result.body.recipient, "founder@lucidmachines.co");
    assert.deepEqual(sentBody.to, ["founder@lucidmachines.co"]);
    assert.ok(sentBody.text.includes("Context: Paper 01 — CentroidSteer"));
    assert.ok(sentBody.html.includes("Paper 01 — CentroidSteer"));
  });

  it("returns 502 on Resend failure without leaking the API key", async () => {
    const secret = "re_super_secret_do_not_leak";
    const result = await handleContactRequest(validPayload, {
      env: { RESEND_API_KEY: secret },
      clientIp: "10.0.0.5",
      fetchImpl: async () =>
        new Response(JSON.stringify({ message: `Unauthorized for ${secret}` }), {
          status: 422,
        }),
    });

    assert.equal(result.status, 502);
    assert.equal(JSON.stringify(result.body).includes(secret), false);
  });

  it("rate limits after 5 requests from the same IP within 10 minutes", async () => {
    const mockFetch = async () =>
      new Response(JSON.stringify({ id: "email_rate" }), { status: 200 });

    const baseTime = 1_700_000_000_000;
    for (let i = 0; i < 5; i += 1) {
      const ok = await handleContactRequest(validPayload, {
        env: { RESEND_API_KEY: "re_test_key" },
        clientIp: "203.0.113.9",
        now: baseTime + i * 1000,
        fetchImpl: mockFetch,
      });
      assert.equal(ok.status, 200);
    }

    const limited = await handleContactRequest(validPayload, {
      env: { RESEND_API_KEY: "re_test_key" },
      clientIp: "203.0.113.9",
      now: baseTime + 6000,
      fetchImpl: mockFetch,
    });

    assert.equal(limited.status, 429);
    assert.ok(Number(limited.headers?.["Retry-After"]) >= 1);
  });

  it("delivers to both contact@ and founder@ with distinct default noreply sender", async () => {
    const sentPayloads = [];
    const mockFetch = async (_url, init) => {
      sentPayloads.push(JSON.parse(init.body));
      return new Response(JSON.stringify({ id: `email_${sentPayloads.length}` }), { status: 200 });
    };

    const generalRes = await handleContactRequest(
      { ...validPayload, channel: "general" },
      { env: { RESEND_API_KEY: "re_test_key" }, clientIp: "10.0.0.10", fetchImpl: mockFetch },
    );
    const founderRes = await handleContactRequest(
      { ...validPayload, channel: "founder" },
      { env: { RESEND_API_KEY: "re_test_key" }, clientIp: "10.0.0.11", fetchImpl: mockFetch },
    );

    assert.equal(generalRes.status, 200);
    assert.equal(generalRes.body.recipient, "contact@lucidmachines.co");
    assert.equal(founderRes.status, 200);
    assert.equal(founderRes.body.recipient, "founder@lucidmachines.co");

    assert.equal(sentPayloads[0].from, "Lucid Machines <noreply@lucidmachines.co>");
    assert.deepEqual(sentPayloads[0].to, ["contact@lucidmachines.co"]);
    assert.equal(sentPayloads[1].from, "Lucid Machines <noreply@lucidmachines.co>");
    assert.deepEqual(sentPayloads[1].to, ["founder@lucidmachines.co"]);
  });

  it("supports optional per-channel sender override and GET returns 405", async () => {
    let sentFrom = "";
    const founderRes = await handleContactRequest(
      { ...validPayload, channel: "founder" },
      {
        env: {
          RESEND_API_KEY: "re_test_key",
          RESEND_FROM_EMAIL_FOUNDER: "Lucid Machines Research <research@lucidmachines.co>",
        },
        clientIp: "10.0.0.12",
        fetchImpl: async (_url, init) => {
          sentFrom = JSON.parse(init.body).from;
          return new Response(JSON.stringify({ id: "email_override" }), { status: 200 });
        },
      },
    );

    assert.equal(founderRes.status, 200);
    assert.equal(sentFrom, "Lucid Machines Research <research@lucidmachines.co>");

    const getRes = await GET();
    assert.equal(getRes.status, 405);
    assert.equal(getRes.headers.get("Allow"), "POST");
    assert.equal(typeof POST, "function");
  });
});
