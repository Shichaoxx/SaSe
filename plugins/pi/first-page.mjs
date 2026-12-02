// 仅在首条完整回复单独请求首页时建立观察窗口。 / Open the window only for a sole page-one request.
export function soleFirstPageRequest(message) {
  if (!["stop", "toolUse"].includes(message?.stopReason) || !Array.isArray(message.content)) return null;
  const calls = message.content.filter(part => part?.type === "toolCall");
  if (calls.length !== 1) return null;
  const call = calls[0];
  return call.name === "sase_page" && call.arguments?.page === 1 && typeof call.id === "string" && call.id
    ? call.id : null;
}
