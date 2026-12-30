import { describe, expect, it } from "vitest";
import { stream } from "../src/api/google-interactions.ts";
import { GOOGLE_AI_ULTRA_MODELS } from "../src/providers/google-ai-ultra.models.ts";
import type { AssistantMessage, FetchFunction, Message } from "../src/types.ts";
import { normalizeContext } from "../src/utils/transcript.ts";

const model = GOOGLE_AI_ULTRA_MODELS["gemini-4-hydrogen"];
const usage = {
	input: 0,
	output: 0,
	cacheRead: 0,
	cacheWrite: 0,
	totalTokens: 0,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

function assistant(source: { api: string; provider: string; model: string }): AssistantMessage {
	return {
		role: "assistant",
		...source,
		content: [
			{ type: "thinking", thinking: "Read the file first.", thinkingSignature: "c2lnbmF0dXJl" },
			{ type: "toolCall", id: "call_1", name: "read_file", arguments: { path: "a.py" } },
		],
		usage,
		stopReason: "toolUse",
		timestamp: 0,
	};
}

const messages = (previous: AssistantMessage): Message[] => [
	{ role: "user", content: "Read a.py", timestamp: 0 },
	previous,
	{
		role: "toolResult",
		toolCallId: "call_1",
		toolName: "read_file",
		content: [{ type: "text", text: "x = 1" }],
		isError: false,
		timestamp: 0,
	},
];

async function sentSteps(history: Message[]): Promise<unknown[]> {
	let body = "";
	const fetch: FetchFunction = async (_url, init) => {
		body = String(init?.body);
		return new Response("", { status: 500 });
	};
	await stream(model, normalizeContext({ messages: history }), {
		headers: { Authorization: "Bearer token" },
		fetch,
		maxRetries: 0,
	}).result();
	return (JSON.parse(body) as { input: unknown[] }).input;
}

describe("google-interactions history replay", () => {
	it("replays the model's own signed thought before its function call", async () => {
		const steps = await sentSteps(
			messages(assistant({ api: "google-interactions", provider: model.provider, model: model.id })),
		);
		expect(steps.slice(1, 3)).toEqual([
			{ type: "thought", signature: "c2lnbmF0dXJl", summary: [{ type: "text", text: "Read the file first." }] },
			{ type: "function_call", id: "call_1", name: "read_file", arguments: { path: "a.py" } },
		]);
	});

	it("marks function calls from another model with Google's skip sentinel", async () => {
		const steps = await sentSteps(
			messages(assistant({ api: "anthropic-messages", provider: "anthropic", model: "claude-opus-5-5" })),
		);
		expect(steps.slice(1, 3)).toEqual([
			{ type: "thought", signature: "skip_thought_signature_validator" },
			{ type: "function_call", id: "call_1", name: "read_file", arguments: { path: "a.py" } },
		]);
	});

	// Regression test for https://github.com/earendil-works/pi/issues/12964
	it("omits empty and lone-surrogate-only user text blocks while preserving images and valid text", async () => {
		const steps = await sentSteps([
			{ role: "user", content: "", timestamp: 1 },
			{ role: "user", content: "\uD83D", timestamp: 2 },
			{
				role: "user",
				content: [
					{ type: "text", text: "" },
					{ type: "image", mimeType: "image/png", data: "iVBORw0KGgo=" },
				],
				timestamp: 3,
			},
			{
				role: "user",
				content: [
					{ type: "text", text: "\uD83D" },
					{ type: "image", mimeType: "image/png", data: "CCCC" },
				],
				timestamp: 4,
			},
			{
				role: "user",
				content: [
					{ type: "text", text: "Follow-up question" },
					{ type: "image", mimeType: "image/jpeg", data: "BBBB" },
				],
				timestamp: 5,
			},
		]);

		expect(steps).toEqual([
			{
				type: "user_input",
				content: [{ type: "image", mime_type: "image/png", data: "iVBORw0KGgo=" }],
			},
			{
				type: "user_input",
				content: [{ type: "image", mime_type: "image/png", data: "CCCC" }],
			},
			{
				type: "user_input",
				content: [
					{ type: "text", text: "Follow-up question" },
					{ type: "image", mime_type: "image/jpeg", data: "BBBB" },
				],
			},
		]);
	});

	// Regression test for https://github.com/earendil-works/pi/issues/12964
	it("omits assistant and image toolResult text blocks that sanitize to empty", async () => {
		const steps = await sentSteps([
			{ role: "user", content: "Inspect this", timestamp: 1 },
			{
				role: "assistant",
				api: model.api,
				provider: model.provider,
				model: model.id,
				usage,
				stopReason: "toolUse",
				content: [
					{ type: "thinking", thinking: "\uD83D" },
					{ type: "thinking", thinking: "\uD83D", thinkingSignature: "sig-1" },
					{ type: "thinking", thinking: " \uD83D ", thinkingSignature: "sig-2" },
					{ type: "text", text: "" },
					{ type: "text", text: "\uD83D" },
					{ type: "text", text: "Checking image" },
					{ type: "toolCall", id: "call_1", name: "inspect", arguments: {} },
					{ type: "toolCall", id: "call_2", name: "inspect", arguments: {} },
				],
				timestamp: 2,
			},
			{
				role: "toolResult",
				toolCallId: "call_1",
				toolName: "inspect",
				isError: false,
				content: [
					{ type: "text", text: "\uD83D" },
					{ type: "image", mimeType: "image/png", data: "AAAA" },
				],
				timestamp: 3,
			},
			{
				role: "toolResult",
				toolCallId: "call_2",
				toolName: "inspect",
				isError: false,
				content: [
					{ type: "text", text: "Captured frame" },
					{ type: "image", mimeType: "image/png", data: "DDDD" },
				],
				timestamp: 4,
			},
		]);

		expect(steps).toEqual([
			{
				type: "user_input",
				content: [{ type: "text", text: "Inspect this" }],
			},
			{
				type: "thought",
				signature: "sig-1",
			},
			{
				type: "thought",
				signature: "sig-2",
			},
			{
				type: "model_output",
				content: [{ type: "text", text: "Checking image" }],
			},
			{
				type: "function_call",
				id: "call_1",
				name: "inspect",
				arguments: {},
			},
			{
				type: "function_call",
				id: "call_2",
				name: "inspect",
				arguments: {},
			},
			{
				type: "function_result",
				call_id: "call_1",
				name: "inspect",
				result: [{ type: "image", mime_type: "image/png", data: "AAAA" }],
			},
			{
				type: "function_result",
				call_id: "call_2",
				name: "inspect",
				result: [
					{ type: "text", text: "Captured frame" },
					{ type: "image", mime_type: "image/png", data: "DDDD" },
				],
			},
		]);
	});
});
