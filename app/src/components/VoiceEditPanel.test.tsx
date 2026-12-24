import { afterEach, describe, expect, it, vi } from "vitest";
import { render, screen, fireEvent, cleanup } from "@testing-library/react";
import "@testing-library/jest-dom/vitest";
import { VoiceEditPanel } from "./VoiceEditPanel";

afterEach(() => {
  cleanup();
});

describe("VoiceEditPanel", () => {
  it("uses companion name in heading, not hardcoded 'Nell'", () => {
    render(
      <VoiceEditPanel
        proposal={{
          auditId: "ia_ve_001",
          oldText: "line",
          newText: "line2",
          rationale: "r",
          evidence: [],
          voiceTemplate: "line\n",
        }}
        persona="mira"
        onAccept={vi.fn()}
        onReject={vi.fn()}
      />,
    );
    expect(screen.getByRole("heading")).toHaveTextContent(/Mira/);
    expect(screen.getByRole("heading").textContent).not.toContain("Nell");
  });

  const proposal = {
    auditId: "ia_ve_001",
    oldText: "I'm fine when tired",
    newText: "I get quieter when tired",
    rationale: "the old wording felt too clipped",
    evidence: ["dream_a", "cryst_b", "tone_c"],
    voiceTemplate: "line A\nI'm fine when tired\nline C\n",
  };

  it("renders the proposed change in context with surrounding lines", () => {
    render(<VoiceEditPanel proposal={proposal} persona="nell" onAccept={vi.fn()} onReject={vi.fn()} />);
    expect(screen.getByText(/line A/)).toBeInTheDocument();
    expect(screen.getByText(/I'm fine when tired/)).toBeInTheDocument();
    expect(screen.getByText(/I get quieter when tired/)).toBeInTheDocument();
    expect(screen.getByText(/line C/)).toBeInTheDocument();
  });

  it("keeps the rationale and diff in the scrolling body and the buttons outside it (#532)", () => {
    const { container } = render(
      <VoiceEditPanel proposal={proposal} persona="nell" onAccept={vi.fn()} onReject={vi.fn()} />,
    );
    const body = container.querySelector(".voice-edit-panel__body");
    expect(body).not.toBeNull();
    expect(body).toContainElement(screen.getByText(/the old wording felt too clipped/));
    expect(body).toContainElement(screen.getByText(/I get quieter when tired/));
    expect(body).not.toContainElement(screen.getByRole("button", { name: /^accept$/i }));
    expect(body).not.toContainElement(screen.getByRole("button", { name: /reject/i }));
  });

  it("shows no evidence line when there is no evidence (#532)", () => {
    render(
      <VoiceEditPanel proposal={{ ...proposal, evidence: [] }} persona="nell" onAccept={vi.fn()} onReject={vi.fn()} />,
    );
    expect(screen.queryByText(/evidence:/i)).toBeNull();
  });

  it("calls onAccept with null when Accept clicked", () => {
    const onAccept = vi.fn();
    render(<VoiceEditPanel proposal={proposal} persona="nell" onAccept={onAccept} onReject={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: /^accept$/i }));
    expect(onAccept).toHaveBeenCalledWith("ia_ve_001", null);
  });

  it("calls onAccept with edited text when Accept with edits is used", () => {
    const onAccept = vi.fn();
    render(<VoiceEditPanel proposal={proposal} persona="nell" onAccept={onAccept} onReject={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: /accept with edits/i }));
    const ta = screen.getByRole("textbox") as HTMLTextAreaElement;
    fireEvent.change(ta, { target: { value: "tweaked line" } });
    fireEvent.click(screen.getByRole("button", { name: /confirm/i }));
    expect(onAccept).toHaveBeenCalledWith("ia_ve_001", "tweaked line");
  });

  it("calls onReject when Reject clicked", () => {
    const onReject = vi.fn();
    render(<VoiceEditPanel proposal={proposal} persona="nell" onAccept={vi.fn()} onReject={onReject} />);
    fireEvent.click(screen.getByRole("button", { name: /reject/i }));
    expect(onReject).toHaveBeenCalledWith("ia_ve_001");
  });

  it("renders old→new diff directly when voiceTemplate is empty", () => {
    const noTemplateProposal = {
      auditId: "ia_ve_002",
      oldText: "old line",
      newText: "new line",
      rationale: "needed freshening",
      evidence: [],
      voiceTemplate: "",
    };
    render(
      <VoiceEditPanel
        proposal={noTemplateProposal}
        persona="nell"
        onAccept={vi.fn()}
        onReject={vi.fn()}
      />,
    );
    expect(screen.getByText((_, el) => el?.textContent === "- old line")).toBeInTheDocument();
    expect(screen.getByText((_, el) => el?.textContent === "+ new line")).toBeInTheDocument();
  });

  const diffLines = (c: HTMLElement) =>
    [...c.querySelectorAll(".voice-edit-panel__diff .diff-line")].map((el) => el.textContent);
  const several = { ...proposal, oldText: "one\n\ntwo", newText: "ONE\nTWO", voiceTemplate: "" };

  it("marks every line of a longer edit as removed or added (#907)", () => {
    const { container } = render(
      <VoiceEditPanel proposal={several} persona="nell" onAccept={vi.fn()} onReject={vi.fn()} />,
    );
    expect(diffLines(container)).toEqual(["- one", "- ", "- two", "+ ONE", "+ TWO"]);
  });

  it("shows no added line for an edit that only removes text (#907)", () => {
    const { container } = render(
      <VoiceEditPanel proposal={{ ...several, newText: "" }} persona="nell" onAccept={vi.fn()} onReject={vi.fn()} />,
    );
    expect(diffLines(container)).toEqual(["- one", "- ", "- two"]);
    expect(screen.getByText("This removes the text and puts nothing in its place.")).toBeInTheDocument();
  });

  it("says why an edit can't be applied and offers only Reject (#907)", () => {
    const { container } = render(
      <VoiceEditPanel
        proposal={{ ...several, oldText: "", newText: "only added", cannotApply: "It names no passage." }}
        persona="nell"
        onAccept={vi.fn()}
        onReject={vi.fn()}
      />,
    );
    expect(diffLines(container)).toEqual(["+ only added"]);
    expect(screen.getByText("This edit can't be applied. It names no passage.")).toBeInTheDocument();
    expect(screen.getAllByRole("button").map((b) => b.textContent)).toEqual(["Reject"]);
  });

  it("a proposal that arrives refused leaves the focus where the user is typing (#907)", () => {
    const panel = (cannotApply: string | null) => (
      <>
        <input aria-label="chat" />
        {cannotApply && (
          <VoiceEditPanel
            proposal={{ ...several, newText: "", cannotApply }}
            persona="nell"
            onAccept={vi.fn()}
            onReject={vi.fn()}
          />
        )}
      </>
    );
    const { rerender } = render(panel(null));
    screen.getByRole("textbox", { name: "chat" }).focus();
    rerender(panel("The text is gone."));
    expect(screen.getByRole("textbox", { name: "chat" })).toHaveFocus();
    // Nor does it say that the text is removed: nothing will be.
    expect(screen.queryByText(/this removes the text/i)).toBeNull();
  });

  it("can't confirm an emptied edit box, which would apply the proposed text instead (#907)", () => {
    render(<VoiceEditPanel proposal={several} persona="nell" onAccept={vi.fn()} onReject={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: /accept with edits/i }));
    for (const value of ["", " \n"]) {
      fireEvent.change(screen.getByRole("textbox"), { target: { value } });
      expect(screen.getByRole("button", { name: /confirm/i })).toBeDisabled();
    }
  });
});
