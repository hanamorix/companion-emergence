import { useState } from "react";
import { describe, it, expect, vi, afterEach } from "vitest";
import { cleanup, render, screen, fireEvent } from "@testing-library/react";
import "@testing-library/jest-dom/vitest";

import { StepVoiceTemplate } from "./StepVoiceTemplate";

function renderStep(chatModel: string, overrides: Partial<Parameters<typeof StepVoiceTemplate>[0]> = {}) {
  const props = {
    step: 5,
    totalSteps: 7,
    template: "default" as const,
    onTemplateChange: vi.fn(),
    chatModel,
    onChatModelChange: vi.fn(),
    onNext: vi.fn(),
    onBack: vi.fn(),
    avatar: null,
    ...overrides,
  };
  render(<StepVoiceTemplate {...props} />);
  return props;
}

describe("StepVoiceTemplate starter names", () => {
  afterEach(cleanup);

  it("sends the example template's own name, not one persona's (#853)", () => {
    const p = renderStep("");
    fireEvent.click(screen.getByText("Original Brain example"));
    expect(p.onTemplateChange).toHaveBeenCalledWith("example");
  });
});

describe("StepVoiceTemplate — optional Claude model (#441)", () => {
  afterEach(cleanup);

  it("tucks the model field under Advanced, collapsed while blank, with the honest hint", () => {
    renderStep("");
    expect(screen.getByText("Advanced").closest("details")).not.toHaveAttribute("open");
    expect(screen.getByText(/Checked when first used/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /continue/i })).not.toBeDisabled();
  });

  it("says a blank field keeps the install's current setting, not the default (#530 review)", () => {
    renderStep("");
    expect(screen.getByText(/Leave blank to keep the current setting/)).toBeInTheDocument();
    expect(screen.queryByText(/keep the default/)).not.toBeInTheDocument();
  });

  it("reports what is typed", () => {
    const p = renderStep("");
    fireEvent.change(screen.getByLabelText("Claude model"), { target: { value: "claude-sonnet-5" } });
    expect(p.onChatModelChange).toHaveBeenCalledWith("claude-sonnet-5");
  });

  it("opens by itself when a model is already set and lets a valid id continue", () => {
    const p = renderStep("claude-sonnet-5");
    expect(screen.getByText("Advanced").closest("details")).toHaveAttribute("open");
    fireEvent.click(screen.getByRole("button", { name: /continue/i }));
    expect(p.onNext).toHaveBeenCalled();
  });

  it("blocks Continue and shows the format hint for an invalid value", () => {
    const p = renderStep("Claude-Sonnet-5");
    expect(screen.getByRole("button", { name: /continue/i })).toBeDisabled();
    expect(screen.getByRole("alert")).toHaveTextContent(/start with claude-/i);
    expect(p.onNext).not.toHaveBeenCalled();
  });

  it("makes no network or Tauri call (syntax only)", () => {
    const fetchSpy = vi.fn();
    vi.stubGlobal("fetch", fetchSpy);
    renderStep("claude-sonnet-5");
    fireEvent.change(screen.getByLabelText("Claude model"), { target: { value: "claude-opus-4-8" } });
    expect(fetchSpy).not.toHaveBeenCalled();
    vi.unstubAllGlobals();
  });

  it("keeps Advanced open while the user edits, even when the field is emptied", () => {
    function Harness() {
      const [m, setM] = useState("claude-sonnet-5");
      return (
        <StepVoiceTemplate
          step={5}
          totalSteps={7}
          template="default"
          onTemplateChange={vi.fn()}
          chatModel={m}
          onChatModelChange={setM}
          onNext={vi.fn()}
          onBack={vi.fn()}
          avatar={null}
        />
      );
    }
    render(<Harness />);
    const details = screen.getByText("Advanced").closest("details")!;
    expect(details).toHaveAttribute("open");
    fireEvent.change(screen.getByLabelText("Claude model"), { target: { value: "" } });
    expect(details).toHaveAttribute("open"); // not collapsed under the user
  });

  it("forces Advanced open when an invalid value is typed, even though it started closed", () => {
    function Harness() {
      const [m, setM] = useState("");
      return (
        <StepVoiceTemplate
          step={5}
          totalSteps={7}
          template="default"
          onTemplateChange={vi.fn()}
          chatModel={m}
          onChatModelChange={setM}
          onNext={vi.fn()}
          onBack={vi.fn()}
          avatar={null}
        />
      );
    }
    render(<Harness />);
    const details = screen.getByText("Advanced").closest("details")!;
    expect(details).not.toHaveAttribute("open"); // blank: collapsed
    fireEvent.change(screen.getByLabelText("Claude model"), { target: { value: "Bad Id" } });
    expect(details).toHaveAttribute("open"); // forced open by the invalid value, not by the initial state
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent(/start with claude-/i);
    expect(alert.closest("details")).toBeNull();
  });
});
