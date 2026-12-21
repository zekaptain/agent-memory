package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"image/color"
	"io"
	"strings"
	"testing"
	"time"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"
)

func testModel(t *testing.T, s screen) (*model, *bytes.Buffer) {
	t.Helper()
	var out bytes.Buffer
	m := newModel(bufio.NewReader(strings.NewReader("")), &out, true)
	m.Update(tea.WindowSizeMsg{Width: 100, Height: 32})
	deliverScreen(t, m, s, 1)
	return m, &out
}

func deliverScreen(t *testing.T, m *model, s screen, id int64) tea.Cmd {
	t.Helper()
	f, err := decodeFrame(screenWire(t, s, id))
	if err != nil {
		t.Fatal(err)
	}
	_, cmd := m.Update(frameMsg{frame: f})
	if m.err != nil {
		t.Fatal(m.err)
	}
	return cmd
}

func keyMsg(name string) tea.KeyPressMsg {
	codes := map[string]rune{
		"up": tea.KeyUp, "down": tea.KeyDown, "left": tea.KeyLeft, "right": tea.KeyRight,
		"enter": tea.KeyEnter, "esc": tea.KeyEscape, "pgup": tea.KeyPgUp, "pgdown": tea.KeyPgDown,
		"home": tea.KeyHome, "end": tea.KeyEnd, "tab": tea.KeyTab, "space": tea.KeySpace,
	}
	if code, ok := codes[name]; ok {
		return tea.KeyPressMsg{Code: code}
	}
	if name == "ctrl+c" {
		return tea.KeyPressMsg{Code: 'c', Mod: tea.ModCtrl}
	}
	return tea.KeyPressMsg{Code: []rune(name)[0], Text: name}
}

func press(m *model, name string) tea.Cmd {
	_, cmd := m.Update(keyMsg(name))
	return cmd
}

func sentAction(t *testing.T, m *model, out *bytes.Buffer, cmd tea.Cmd) action {
	t.Helper()
	if cmd == nil {
		t.Fatal("expected action command")
	}
	msg := cmd()
	if _, ok := msg.(sentMsg); !ok {
		t.Fatalf("not an action command: %T", msg)
	}
	m.Update(msg)
	var got action
	if err := json.Unmarshal(out.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	return got
}

func TestSelectionUsesOnlyArrowsAndEnter(t *testing.T) {
	m, out := testModel(t, syntheticScreen())
	if m.selected != "yes" {
		t.Fatal("first option should start highlighted")
	}
	for _, letter := range []string{"j", "k", "h", "l", "/", "n", "y", "B", "g", "G", "home", "end", "left", "right", "tab", "space"} {
		if cmd := press(m, letter); cmd != nil || m.selected != "yes" || m.waiting {
			t.Fatalf("%q changed selection or submitted", letter)
		}
	}
	press(m, "down")
	if m.selected != "no" {
		t.Fatal("down did not move Huh selection")
	}
	if !strings.Contains(ansi.Strip(m.View().Content), "› No") {
		t.Fatal("down changed bound value but did not redraw highlight")
	}
	press(m, "down")
	press(m, "up")
	if m.selected != "no" {
		t.Fatal("up did not move Huh selection")
	}
	a := sentAction(t, m, out, press(m, "enter"))
	if a.Action != "answer" || a.Value != "no" || a.RequestID != 1 {
		t.Fatalf("wrong highlighted answer: %+v", a)
	}
}

func TestWholeDraftAdmissionQuestionsKeepLessonSubjectAndUnknownNavigation(t *testing.T) {
	for _, slot := range strings.Split(draftSlots, "") {
		for _, question := range []string{
			"Do the supported claims and cited evidence justify this exact rule, including its scope and conditions, without a causal leap or overgeneralization?",
			"Would you store this exact draft?",
		} {
			s := syntheticScreen()
			s.Subject, s.Key = "Draft "+slot, "1:"+slot+".admission"
			s.Question, s.Notice, s.Evidence = question, "", ""
			s.Options = []option{{"y", "Yes"}, {"n", "No"}, {"u", "Unclear"}}
			s.Selected, s.CanBack = "u", true
			s.Drafts = []draft{{Slot: slot, Lesson: "Rule: Keep this exact rule.\nKind: process\nClaims:\n1. True claim. [1]",
				CitedEvidence: "[1] Synthetic evidence.", Focus: ""}}
			m, out := testModel(t, s)
			for _, size := range [][2]int{{60, 24}, {100, 32}, {140, 40}, {40, 35}} {
				m.Update(tea.WindowSizeMsg{Width: size[0], Height: size[1]})
				assertFits(t, m, size[0], size[1])
				if m.tooSmall {
					t.Fatalf("admission question should fit at %v", size)
				}
				view := ansi.Strip(m.View().Content)
				for _, text := range []string{"Draft " + slot, "Rule:", "Unclear"} {
					if !strings.Contains(view, text) {
						t.Fatalf("lost %q at %v:\n%s", text, size, view)
					}
				}
				content := ansi.Strip(m.evidenceContent(m.evidence.Width()))
				if !strings.Contains(content, "Synthetic evidence") || strings.Contains(content, "▶") {
					t.Fatal("whole-draft question should show all evidence without claim focus")
				}
				if m.selected != "u" || out.Len() != 0 {
					t.Fatal("layout submitted or lost unknown answer")
				}
			}
			if a := sentAction(t, m, out, press(m, "b")); a.Action != "back" {
				t.Fatal("back did not reach controller")
			}
			deliverScreen(t, m, s, 2)
			out.Reset()
			if m.selected != "u" {
				t.Fatal("back did not restore Unclear")
			}
			if a := sentAction(t, m, out, press(m, "enter")); a.Value != "u" {
				t.Fatal("unknown answer changed at protocol boundary")
			}
		}
	}
}

func TestEvidencePagingNeverSubmitsAndKeepsQuestionFixed(t *testing.T) {
	m, out := testModel(t, syntheticScreen())
	before := m.View().Content
	questionLine := strings.Index(before, "Did the turn fail?")
	press(m, "down")
	press(m, "pgdown")
	if m.evidence.YOffset() == 0 || m.selected != "no" || m.waiting || out.Len() != 0 {
		t.Fatal("evidence paging altered form/submitted")
	}
	after := m.View().Content
	if strings.Count(before[:questionLine], "\n") !=
		strings.Count(after[:strings.Index(after, "Did the turn fail?")], "\n") {
		t.Fatal("evidence scrolling moved fixed question")
	}
	press(m, "pgup")
	if m.evidence.YOffset() != 0 {
		t.Fatal("page up did not restore evidence")
	}
}

func TestPagersRestoreHighlightAndEvidenceOffset(t *testing.T) {
	m, out := testModel(t, syntheticScreen())
	press(m, "down")
	press(m, "pgdown")
	offset := m.evidence.YOffset()
	for _, shortcut := range []string{"p", "?"} {
		press(m, shortcut)
		if m.pagerTitle == "" {
			t.Fatal("pager not opened")
		}
		press(m, "pgdown")
		press(m, "down")
		if m.pager.YOffset() == 0 {
			t.Fatal("pager did not scroll")
		}
		pagerOffset := m.pager.YOffset()
		press(m, "enter")
		press(m, "s")
		press(m, "j")
		if m.waiting || m.pager.YOffset() != pagerOffset {
			t.Fatal("pager accepted a disabled key or submitted")
		}
		press(m, "end")
		if !m.pager.AtBottom() {
			t.Fatal("end did not reach bottom")
		}
		press(m, "home")
		if !m.pager.AtTop() {
			t.Fatal("home did not reach top")
		}
		press(m, "q")
		if m.pagerTitle != "" || m.selected != "no" ||
			m.evidence.YOffset() != offset || out.Len() != 0 {
			t.Fatal("pager return lost state or sent action")
		}
	}
	press(m, "p")
	press(m, "esc")
	if m.pagerTitle != "" {
		t.Fatal("escape did not close pager")
	}
}

func compareScreen() screen {
	s := syntheticScreen()
	s.Subject, s.Key, s.Question = "Compare drafts", "1:preferred", "Which lesson is better?"
	s.Options = []option{{"A", "Draft A"}, {"B", "Draft B"}, {"tie", "Tie"}}
	s.Drafts = []draft{
		{"A", "Lesson Alpha [literal]", strings.Repeat("Alpha cited evidence 界\n", 50), ""},
		{"B", "Lesson Beta", strings.Repeat("Beta cited evidence e\u0301\n", 50), ""},
	}
	s.Evidence = ""
	return s
}

func TestBackOnComparisonIsNotDraftBAndRestoresControllerAnswer(t *testing.T) {
	s := compareScreen()
	s.Selected = "B"
	m, out := testModel(t, s)
	press(m, "pgdown")
	offset := m.evidence.YOffset()
	a := sentAction(t, m, out, press(m, "b"))
	if a.Action != "back" || a.Value != "" {
		t.Fatalf("b must be a navigation action, not draft B: %+v", a)
	}
	deliverScreen(t, m, s, 2)
	if m.selected != "B" || m.evidence.YOffset() != offset {
		t.Fatal("controller selection/evidence offset not restored on back")
	}
	out.Reset()
	a = sentAction(t, m, out, press(m, "enter"))
	if a.Action != "answer" || a.Value != "B" || a.RequestID != 2 {
		t.Fatal("enter did not choose the restored draft B")
	}
}

func notesScreen() screen {
	s := syntheticScreen()
	s.Subject, s.Key, s.Question = "Notes", "1:notes", "Add a note?"
	s.Note = "Existing "
	s.Options = []option{{"edit", "Add/edit note"}, {"continue", "Continue"}}
	return s
}

func TestNotesUseBoundHuhInputAndLiteralShortcuts(t *testing.T) {
	m, out := testModel(t, notesScreen())
	press(m, "enter") // edit is strictly local.
	if !m.editing || m.waiting || out.Len() != 0 || m.note != "Existing " {
		t.Fatal("edit sent an action or failed to bind existing note")
	}
	for _, letter := range []string{"q", "s", "b", "r", "p", "?", "j", "/", "界"} {
		press(m, letter)
	}
	if m.note != "Existing qsbrp?j/界" || m.pagerTitle != "" || m.waiting {
		t.Fatalf("shortcuts were not literal note text: %q", m.note)
	}
	a := sentAction(t, m, out, press(m, "enter"))
	if a.Action != "note" || a.Value != "Existing qsbrp?j/界" {
		t.Fatalf("wrong bound note: %+v", a)
	}
	s := notesScreen()
	s.Note, s.Selected = a.Value, "continue"
	deliverScreen(t, m, s, 2)
	if m.editing || m.selected != "continue" {
		t.Fatal("accepted note did not return to selected Continue")
	}
	out.Reset()
	a = sentAction(t, m, out, press(m, "enter"))
	if a.Action != "answer" || a.Value != "continue" {
		t.Fatal("Continue did not reach controller")
	}
}

func TestNoteCancelAndSanitizedPaste(t *testing.T) {
	m, out := testModel(t, notesScreen())
	press(m, "enter")
	m.Update(tea.PasteMsg{Content: "\x1b[31m pasted\nline\x1b]52;c;bad\a"})
	if m.note != "Existing  pasted line" {
		t.Fatalf("unsafe note paste: %q", m.note)
	}
	press(m, "esc")
	if m.editing || m.screen.Note != "Existing " || out.Len() != 0 || m.waiting {
		t.Fatal("cancel saved or failed to exit editor")
	}
	press(m, "enter")
	if m.note != "Existing " {
		t.Fatal("cancelled edit replaced controller note")
	}
	m.Update(tea.PasteMsg{Content: strings.Repeat("界", 1400)})
	if cmd := press(m, "enter"); cmd != nil || m.waiting || m.noteError == "" {
		t.Fatal("multibyte note exceeded byte limit without validation")
	}
}

func TestWaitingSaveRequiresControllerAcknowledgment(t *testing.T) {
	s := syntheticScreen()
	s.Subject, s.Question = "Summary", "Save these labels?"
	s.Options = []option{{"save", "Save labels"}, {"redo", "Redo item"}}
	s.CanRedo = true
	m, out := testModel(t, s)
	cmd := press(m, "enter")
	if !m.waiting {
		t.Fatal("must enter waiting before sending action")
	}
	before := out.Len()
	for _, name := range []string{"enter", "down", "s", "b", "r"} {
		if press(m, name) != nil || out.Len() != before {
			t.Fatal("a second action escaped while waiting")
		}
	}
	a := sentAction(t, m, out, cmd)
	if a.Action != "answer" || a.Value != "save" || !m.waiting {
		t.Fatal("saving did not wait for controller")
	}
	v := ansi.Strip(m.View().Content)
	if !strings.Contains(v, "Waiting for controller") || strings.Contains(v, "Saved") {
		t.Fatal("frontend claimed local save success")
	}
	_, done := m.Update(frameMsg{frame: frame{protocolVersion, 2, "done", nil, "Saved"}})
	if done == nil || m.err != nil {
		t.Fatal("done acknowledgment did not quit cleanly")
	}
	if _, ok := done().(tea.QuitMsg); !ok {
		t.Fatal("done did not use normal Tea cleanup")
	}
}

func TestNavigationAvailabilityAndDistinctRedo(t *testing.T) {
	for _, subject := range []string{"Turn", "Review", "Summary"} {
		s := syntheticScreen()
		s.Subject, s.CanBack, s.CanRedo = subject, false, true
		m, out := testModel(t, s)
		if press(m, "b") != nil || m.waiting {
			t.Fatal("disabled back emitted")
		}
		cmd := press(m, "r")
		if subject == "Turn" {
			if cmd != nil || m.waiting {
				t.Fatal("redo available outside review/summary")
			}
		} else if a := sentAction(t, m, out, cmd); a.Action != "redo" {
			t.Fatal("redo shortcut conflated with answer")
		}
	}
	for _, shortcut := range []string{"s", "q", "ctrl+c"} {
		m, out := testModel(t, syntheticScreen())
		a := sentAction(t, m, out, press(m, shortcut))
		want := "quit"
		if shortcut == "s" {
			want = "skip"
		}
		if a.Action != want {
			t.Fatalf("%s emitted %s", shortcut, a.Action)
		}
	}
}

func TestModelRejectsRequestReorderingAndUnsolicitedScreens(t *testing.T) {
	for _, tc := range []struct {
		id      int64
		waiting bool
	}{{1, false}, {0, true}, {1, true}, {2, false}} {
		m, _ := testModel(t, syntheticScreen())
		m.waiting = tc.waiting
		f := frame{protocolVersion, tc.id, "screen", m.screen, ""}
		_, cmd := m.Update(frameMsg{frame: f})
		if m.err != errProtocol || cmd == nil {
			t.Fatalf("invalid request accepted: %+v", tc)
		}
	}
}

func TestErrorsAndEOFUseNormalTeaQuit(t *testing.T) {
	for _, e := range []error{errClosed, errProtocol, errWrite} {
		m, _ := testModel(t, syntheticScreen())
		var msg tea.Msg = frameMsg{err: e}
		if e == errWrite {
			msg = sentMsg{err: e}
		}
		_, cmd := m.Update(msg)
		if m.err != e {
			t.Fatal("error not propagated")
		}
		if _, ok := cmd().(tea.QuitMsg); !ok {
			t.Fatal("error bypassed normal Tea cleanup")
		}
	}
}

func TestControllerEOFExitsRealProgramWhileHumanIdleOrWaiting(t *testing.T) {
	for _, waiting := range []bool{false, true} {
		t.Run(map[bool]string{false: "idle", true: "waiting"}[waiting], func(t *testing.T) {
			pr, pw := io.Pipe()
			defer pr.Close()
			defer pw.Close()
			var out bytes.Buffer
			m := newModel(bufio.NewReader(pr), &out, true)
			ready := make(chan struct{}, 1)
			sent := make(chan struct{}, 1)
			p := tea.NewProgram(m, tea.WithInput(nil), tea.WithOutput(io.Discard), tea.WithoutRenderer(),
				tea.WithWindowSize(100, 32), tea.WithFilter(func(_ tea.Model, msg tea.Msg) tea.Msg {
					switch v := msg.(type) {
					case frameMsg:
						if v.frame.Type == "screen" {
							ready <- struct{}{}
						}
					case sentMsg:
						sent <- struct{}{}
					}
					return msg
				}))
			result := make(chan error, 1)
			go func() {
				_, err := p.Run()
				result <- err
			}()
			if _, err := pw.Write(screenWire(t, syntheticScreen(), 1)); err != nil {
				t.Fatal(err)
			}
			select {
			case <-ready:
			case <-time.After(3 * time.Second):
				p.Kill()
				t.Fatal("program did not receive screen")
			}
			if waiting {
				p.Send(keyMsg("enter"))
				select {
				case <-sent:
				case <-time.After(3 * time.Second):
					p.Kill()
					t.Fatal("program did not send action")
				}
			}
			pw.Close()
			select {
			case err := <-result:
				if err != nil || m.err != errClosed {
					t.Fatalf("EOF not normal cleanup: run=%v model=%v", err, m.err)
				}
			case <-time.After(3 * time.Second):
				p.Kill()
				t.Fatal("EOF did not stop program while user was idle")
			}
		})
	}
}

func TestResizePreservesFormAndScrollableEvidence(t *testing.T) {
	m, _ := testModel(t, syntheticScreen())
	press(m, "down")
	press(m, "pgdown")
	field := m.selection
	offset := m.evidence.YOffset()
	for _, size := range [][2]int{{80, 30}, {140, 50}, {40, 35}, {100, 32}} {
		m.Update(tea.WindowSizeMsg{Width: size[0], Height: size[1]})
		if m.selected != "no" || m.selection != field || m.evidence.YOffset() != offset {
			t.Fatalf("resize lost state at %v: selected=%s offset=%d", size, m.selected, m.evidence.YOffset())
		}
		if m.tooSmall {
			t.Fatalf("usable size %v considered too small", size)
		}
		assertFits(t, m, size[0], size[1])
	}
}

func TestWidthChangesRestoreTerminalTabStops(t *testing.T) {
	m, _ := testModel(t, syntheticScreen())
	for _, width := range []int{60, 42, 110, 60, 140} {
		_, cmd := m.Update(tea.WindowSizeMsg{Width: width, Height: 38})
		if cmd == nil {
			t.Fatal("width change did not restore tab stops and repaint")
		}
	}
	_, cmd := m.Update(tea.WindowSizeMsg{Width: 140, Height: 45})
	if cmd != nil {
		t.Fatal("height-only resize unnecessarily reset tab stops")
	}
}

func assertFits(t *testing.T, m *model, width, height int) {
	t.Helper()
	v := m.View()
	if !v.AltScreen {
		t.Fatal("frontend left full-screen mode")
	}
	if lipgloss.Width(v.Content) > width || lipgloss.Height(v.Content) > height {
		t.Fatalf("render %dx%d exceeds %dx%d:\n%s", lipgloss.Width(v.Content),
			lipgloss.Height(v.Content), width, height, v.Content)
	}
}

func TestUnicodeLayoutsAndLightDarkNoColor(t *testing.T) {
	for _, s := range []screen{syntheticScreen(), compareScreen(), notesScreen()} {
		for _, noColor := range []bool{false, true} {
			for _, bg := range []color.Color{color.Black, color.White} {
				for _, size := range [][2]int{{140, 45}, {80, 30}, {40, 35}, {20, 10}, {100, 9}, {1, 1}} {
					m, _ := testModel(t, s)
					m.styles.noColor = noColor
					m.Update(tea.BackgroundColorMsg{Color: bg})
					m.Update(tea.WindowSizeMsg{Width: size[0], Height: size[1]})
					assertFits(t, m, size[0], size[1])
					view := m.View().Content
					if noColor && strings.Contains(view, "\x1b") {
						t.Fatal("NO_COLOR view contains ANSI styling")
					}
					if size[0] < 38 || size[1] < 15 {
						if !m.tooSmall || !strings.Contains(view, "Resize") && size[0] > 10 {
							t.Fatal("undersized controls were not replaced by resize message")
						}
					}
				}
			}
		}
	}
}

func TestComparisonColumnsStackAtNarrowWidths(t *testing.T) {
	m, _ := testModel(t, compareScreen())
	m.Update(tea.WindowSizeMsg{Width: 140, Height: 40})
	content := ansi.Strip(m.evidenceContent(m.evidence.Width()))
	a, b := strings.Index(content, "Draft A · Lesson"), strings.Index(content, "Draft B · Lesson")
	if a < 0 || b < 0 || strings.Count(content[:a], "\n") != strings.Count(content[:b], "\n") {
		t.Fatal("wide comparison did not put drafts side by side")
	}
	if !strings.Contains(content, "Alpha cited evidence 界") || !strings.Contains(content, "[literal]") {
		t.Fatal("comparison lost literal lesson or citation")
	}
	m.Update(tea.WindowSizeMsg{Width: 80, Height: 30})
	content = ansi.Strip(m.evidenceContent(m.evidence.Width()))
	a, b = strings.Index(content, "Draft A · Lesson"), strings.Index(content, "Draft B · Lesson")
	if strings.Count(content[:a], "\n") >= strings.Count(content[:b], "\n") {
		t.Fatal("narrow comparison did not stack drafts")
	}
	press(m, "end") // Not a selection jump.
	if m.selected != "A" {
		t.Fatal("disabled letter/jump navigation returned")
	}
}

func TestThreeFourDraftLayoutPagingAndNavigation(t *testing.T) {
	for _, count := range []int{3, 4} {
		s := multiDraftScreen(count)
		m, out := testModel(t, s)
		for _, size := range [][2]int{{140, 45}, {80, 30}, {40, 35}} {
			m.Update(tea.WindowSizeMsg{Width: size[0], Height: size[1]})
			assertFits(t, m, size[0], size[1])
			if m.tooSmall {
				t.Fatalf("%d drafts should fit at %v", count, size)
			}
			content := ansi.Strip(m.evidenceContent(m.evidence.Width()))
			previous := -1
			for _, d := range s.Drafts {
				pos := strings.Index(content, "Draft "+d.Slot+" · Lesson")
				if pos < 0 || pos <= previous || !strings.Contains(content, "Cited evidence for "+d.Slot) {
					t.Fatal("stacked comparison lost a draft or its citations")
				}
				if previous >= 0 && strings.Count(content[:previous], "\n") >= strings.Count(content[:pos], "\n") {
					t.Fatal("three/four draft cards must stack")
				}
				previous = pos
			}
			for !m.evidence.AtBottom() {
				before := m.evidence.YOffset()
				press(m, "pgdown")
				if before == m.evidence.YOffset() {
					t.Fatal("evidence paging stalled")
				}
			}
			view := ansi.Strip(m.View().Content)
			if !strings.Contains(view, "Cited evidence for "+s.Drafts[count-1].Slot) ||
				!strings.Contains(view, s.Question) || m.selected != s.Selected || out.Len() != 0 {
				t.Fatal("paging lost the last draft, fixed question, or selected option")
			}
		}
		// At the bottom, a waiting-state height change may legitimately clamp
		// the offset. Exercise restoration away from that boundary.
		press(m, "pgup")
		offset := m.evidence.YOffset()
		if a := sentAction(t, m, out, press(m, "b")); a.Action != "back" {
			t.Fatal("back was mistaken for a draft choice")
		}
		deliverScreen(t, m, s, 2)
		if m.selected != s.Selected || m.evidence.YOffset() != offset {
			t.Fatalf("comparison navigation: selected %q want %q; offset %d want %d",
				m.selected, s.Selected, m.evidence.YOffset(), offset)
		}
		out.Reset()
		if a := sentAction(t, m, out, press(m, "enter")); a.Value != s.Selected {
			t.Fatal("C/D selection did not reach controller")
		}
		for i, subject := range []string{"Notes", "Summary", "Review"} {
			s.Subject, s.Key = subject, subject
			m.waiting = true
			deliverScreen(t, m, s, int64(i+3))
			assertFits(t, m, 40, 35)
			if !strings.Contains(ansi.Strip(m.View().Content), subject) {
				t.Fatal("subject heading was lost")
			}
		}
	}
}

func TestClaimFocusTitleAndEvidenceTag(t *testing.T) {
	for _, slot := range []string{"A", "B", "C", "D"} {
		s := syntheticScreen()
		s.Subject, s.Key = "Draft "+slot, "1:"+slot+".c2.grounded"
		s.Question = "Does this claim have evidence in the lines it cites?"
		s.Evidence = ""
		s.Drafts = []draft{{slot, "Rule: Check first.\nClaims:\n▶ 2. Claim text.", "[2] evidence", "Claim 2 of 3"}}
		m, _ := testModel(t, s)
		for _, width := range []int{40, 80, 140} {
			m.Update(tea.WindowSizeMsg{Width: width, Height: 40})
			assertFits(t, m, width, 40)
			view := ansi.Strip(m.View().Content)
			if strings.Count(view, "Draft "+slot+" · Claim 2 of 3") != 2 {
				t.Fatalf("claim title and evidence tag missing at %d:\n%s", width, view)
			}
		}
	}
	m, _ := testModel(t, compareScreen())
	view := ansi.Strip(m.evidenceContent(140))
	if !strings.Contains(view, "Draft A · Lesson") ||
		!strings.Contains(view, "Draft B · Lesson") || strings.Contains(view, "Claim 2") {
		t.Fatal("comparison inherited claim focus")
	}
}

func TestEditorAndPagerResizeRetainState(t *testing.T) {
	m, _ := testModel(t, notesScreen())
	press(m, "enter")
	press(m, "界")
	editor := m.editor
	m.Update(tea.WindowSizeMsg{Width: 80, Height: 35})
	if m.editor != editor || m.note != "Existing 界" || !m.editing {
		t.Fatal("resize reconstructed editor")
	}
	assertFits(t, m, 80, 35)
	press(m, "esc")
	press(m, "down")
	press(m, "pgdown")
	evidenceOffset := m.evidence.YOffset()
	press(m, "p")
	press(m, "pgdown")
	pagerOffset := m.pager.YOffset()
	m.Update(tea.WindowSizeMsg{Width: 70, Height: 35})
	if m.pager.YOffset() != pagerOffset {
		t.Fatal("resize lost pager offset")
	}
	assertFits(t, m, 70, 35)
	press(m, "esc")
	if m.selected != "continue" || m.evidence.YOffset() != evidenceOffset {
		t.Fatal("pager resize/return lost form or evidence")
	}
}

func TestTooSmallAllowsQuitWithoutInvisibleAnswer(t *testing.T) {
	m, out := testModel(t, syntheticScreen())
	m.Update(tea.WindowSizeMsg{Width: 30, Height: 8})
	if !m.tooSmall || press(m, "enter") != nil || m.waiting {
		t.Fatal("hidden controls accepted an answer")
	}
	if a := sentAction(t, m, out, press(m, "q")); a.Action != "quit" {
		t.Fatal("too-small view disabled quit")
	}
}

func TestUnicodeQuestionAndOptionWrapUseDisplayCells(t *testing.T) {
	s := syntheticScreen()
	s.Question = strings.Repeat("界 e\u0301 👩‍💻 ", 8) + "[literal question]"
	s.Options = []option{
		{"yes", strings.Repeat("界 e\u0301 ", 8) + "Yes"},
		{"no", strings.Repeat("👩‍💻 ", 8) + "No"},
	}
	m, _ := testModel(t, s)
	for _, width := range []int{40, 80, 140} {
		m.Update(tea.WindowSizeMsg{Width: width, Height: 60})
		if m.tooSmall {
			t.Fatal("Unicode controls should fit this tall screen")
		}
		assertFits(t, m, width, 60)
		view := ansi.Strip(m.View().Content)
		if !strings.Contains(view, "[literal") || !strings.Contains(view, "question]") {
			t.Fatal("literal brackets were interpreted or dropped")
		}
	}
	m.Update(tea.WindowSizeMsg{Width: 40, Height: 12})
	if !m.tooSmall || press(m, "enter") != nil {
		t.Fatal("wrapped controls submitted while not visible")
	}
}

func TestFooterContainsOnlyAvailableControlsInWrappedPairs(t *testing.T) {
	s := syntheticScreen()
	s.CanBack = false
	m, _ := testModel(t, s)
	m.Update(tea.WindowSizeMsg{Width: 40, Height: 40})
	footer := ansi.Strip(m.footer)
	if strings.Contains(footer, "b back") || strings.Contains(footer, "r redo") ||
		!strings.Contains(footer, "enter confirm") || !strings.Contains(footer, "p projection") ||
		!strings.Contains(footer, "? guide") || !strings.Contains(footer, "s skip") ||
		!strings.Contains(footer, "q quit") || !strings.Contains(footer, "\n") {
		t.Fatalf("wrong available/wrapped key help: %s", footer)
	}
	if lipgloss.Width(footer) > 38 {
		t.Fatal("footer exceeded measured available width")
	}
}

func TestTrialSubjectRendersAndNavigates(t *testing.T) {
	s := syntheticScreen()
	s.Subject = "Trial"
	s.Key = "1:met_checks"
	s.Metadata = "Task: t-h1 · Project: demo · Checks: passed"
	s.Evidence = "REQUEST\nFix the bug.\n\nCHECKS\nunit: passed\n\nREPO CHANGES\napp.py\n\nLAST REPLY\nDone."
	s.Projection = s.Evidence + "\n\nFULL DIFF\n+return 2"
	s.Question = "Did this trial meet the task's checks and required behavior?"
	s.Options = []option{{"y", "Yes"}, {"n", "No"}}
	s.Selected = "y"
	s.CanBack = false
	s.CanRedo = false

	m, out := testModel(t, s)
	for _, size := range [][2]int{{60, 24}, {100, 32}, {140, 40}} {
		m.Update(tea.WindowSizeMsg{Width: size[0], Height: size[1]})
		assertFits(t, m, size[0], size[1])
		if m.tooSmall {
			t.Fatalf("trial screen should fit at %v", size)
		}
		view := ansi.Strip(m.View().Content)
		for _, want := range []string{"Trial", "Fix the bug.", "Did this trial meet", "Yes", "No"} {
			if !strings.Contains(view, want) {
				t.Fatalf("missing %q in trial view at %v:\n%s", want, size, view)
			}
		}
	}
	// Redo is not allowed on Trial screens even if CanRedo is somehow set.
	if m.canRedo() {
		t.Fatal("redo must not be active on Trial subject")
	}
	press(m, "down")
	a := sentAction(t, m, out, press(m, "enter"))
	if a.Action != "answer" || a.Value != "n" {
		t.Fatalf("expected answer 'n', got %+v", a)
	}
}

func reviewScreen(subject, key string) screen {
	s := syntheticScreen()
	s.Subject = subject
	s.Key = key
	s.Metadata = "memory mem_1 · quarantined · tool_output"
	s.Evidence = strings.Repeat("Memory content line 界 e\u0301\n", 60)
	s.Projection = strings.Repeat("Full provenance line [literal]\n", 80)
	s.Guide = strings.Repeat("Review guide line.\n", 60)
	s.Drafts = []draft{}
	s.Question = "Approve this memory?"
	s.Options = []option{{"approve", "Approve"}, {"retire", "Retire"}}
	s.CanBack = true
	if subject == "Reason" {
		s.Question = "Add a reason?"
		s.Note = "Existing "
		s.Options = []option{{"edit", "Add/edit reason"}, {"continue", "Continue"}}
	}
	if subject == "Summary" {
		s.Question = "Apply these review decisions?"
		s.Options = []option{{"apply", "Apply"}, {"redo", "Redo item"}}
		s.CanRedo = true
	}
	return s
}

func TestMemoryReviewChromeAndNonReviewUnchanged(t *testing.T) {
	cases := []struct {
		subject string
		key     string
		wantTag string
	}{
		{"Memory", "review:mem_1:decision", "Memory   ·   0%"},
		{"Reason", "review:mem_1:reason", "Reason   ·   0%"},
		{"Summary", "review:summary", "Review summary   ·   0%"},
		{"Turn", "review:fallback", "Turn   ·   0%"},
	}
	for _, tc := range cases {
		t.Run(tc.subject, func(t *testing.T) {
			m, _ := testModel(t, reviewScreen(tc.subject, tc.key))
			m.Update(tea.WindowSizeMsg{Width: 120, Height: 35})
			view := ansi.Strip(m.View().Content)
			if !strings.Contains(view, "MEM / REVIEW   1 of 3   ·   "+tc.subject) {
				t.Fatalf("missing MEM / REVIEW header:\n%s", view)
			}
			if !strings.Contains(view, tc.wantTag) {
				t.Fatalf("missing evidence tag %q:\n%s", tc.wantTag, view)
			}
			footer := ansi.Strip(m.footer)
			for _, want := range []string{"p provenance", "pgup/pgdn scroll", "? guide"} {
				if !strings.Contains(footer, want) {
					t.Fatalf("missing footer label %q in %q", want, footer)
				}
			}
			if strings.Contains(footer, "p projection") || strings.Contains(footer, "pgup/pgdn evidence") {
				t.Fatalf("review footer kept judge labels: %q", footer)
			}
		})
	}

	m, _ := testModel(t, syntheticScreen())
	m.Update(tea.WindowSizeMsg{Width: 120, Height: 35})
	view := ansi.Strip(m.View().Content)
	if !strings.Contains(view, "JUDGE / LABEL   1 of 3   ·   Turn") || !strings.Contains(view, "Evidence   ·   0%") {
		t.Fatalf("non-review screen changed header or tag:\n%s", view)
	}
	footer := ansi.Strip(m.footer)
	for _, want := range []string{"p projection", "pgup/pgdn evidence", "? guide"} {
		if !strings.Contains(footer, want) {
			t.Fatalf("non-review footer missing %q in %q", want, footer)
		}
	}
}

func TestMemoryReviewPagersTitlesAndStateRestore(t *testing.T) {
	m, out := testModel(t, reviewScreen("Memory", "review:mem_1:decision"))
	press(m, "down")
	press(m, "pgdown")
	offset := m.evidence.YOffset()
	if offset == 0 {
		t.Fatal("review evidence did not scroll")
	}
	cases := []struct {
		shortcut  string
		wantTitle string
		closeKey  string
	}{
		{"p", "Full provenance", "esc"},
		{"?", "Review guide", "q"},
	}
	for _, tc := range cases {
		press(m, tc.shortcut)
		if m.pagerTitle != tc.wantTitle {
			t.Fatalf("%s opened pager %q, want %q", tc.shortcut, m.pagerTitle, tc.wantTitle)
		}
		if !strings.Contains(ansi.Strip(m.View().Content), tc.wantTitle) {
			t.Fatalf("pager view missing title %q", tc.wantTitle)
		}
		press(m, tc.closeKey)
		if m.pagerTitle != "" || m.selected != "retire" || m.evidence.YOffset() != offset || out.Len() != 0 {
			t.Fatalf("closing %s pager lost state or emitted action", tc.wantTitle)
		}
	}

	nonReview, _ := testModel(t, syntheticScreen())
	press(nonReview, "p")
	if nonReview.pagerTitle != "Full projection" {
		t.Fatalf("non-review p opened %q", nonReview.pagerTitle)
	}
	press(nonReview, "esc")
	press(nonReview, "?")
	if nonReview.pagerTitle != "Labeling guide" {
		t.Fatalf("non-review ? opened %q", nonReview.pagerTitle)
	}
}

func TestReasonSubjectEditorShortcutsCancelAndBlankClear(t *testing.T) {
	s := reviewScreen("Reason", "review:mem_1:reason")
	s.Evidence = "Memory content line"
	m, out := testModel(t, s)
	if !strings.Contains(ansi.Strip(m.evidenceContent(m.evidence.Width())), "Current reason\nExisting ") {
		t.Fatalf("missing Current reason preview:\n%s", m.evidenceContent(m.evidence.Width()))
	}
	if view := ansi.Strip(m.View().Content); !strings.Contains(view, "Current reason") || !strings.Contains(view, "Existing") {
		t.Fatalf("Current reason preview not visible in view:\n%s", view)
	}
	noNote := reviewScreen("Reason", "review:mem_1:reason")
	noNote.Evidence = "Memory content line"
	noNote.Note = ""
	nm, _ := testModel(t, noNote)
	if strings.Contains(ansi.Strip(nm.View().Content), "Current reason") {
		t.Fatal("empty reason showed Current reason preview")
	}
	press(m, "enter")
	if !m.editing || m.waiting || out.Len() != 0 || m.note != "Existing " {
		t.Fatal("edit on Reason sent an action or failed to bind existing reason")
	}
	editingView := ansi.Strip(m.View().Content)
	if !strings.Contains(editingView, "Reason · single line · 4096 bytes maximum") {
		t.Fatalf("missing Reason editor header:\n%s", editingView)
	}
	for _, letter := range []string{"q", "s", "b", "r", "p", "?"} {
		press(m, letter)
	}
	if m.note != "Existing qsbrp?" || m.pagerTitle != "" || m.waiting {
		t.Fatalf("shortcuts were not literal reason text: %q", m.note)
	}
	press(m, "esc")
	if m.editing || m.screen.Note != "Existing " || out.Len() != 0 || m.waiting {
		t.Fatal("esc cancel saved or failed to exit Reason editor")
	}
	press(m, "enter")
	if m.note != "Existing " {
		t.Fatal("cancelled edit replaced controller reason")
	}
	press(m, "x")
	a := sentAction(t, m, out, press(m, "enter"))
	if a.Action != "note" || a.Value != "Existing x" {
		t.Fatalf("wrong submitted reason: %+v", a)
	}

	// Blank value is allowed and clears back to default; check placeholder too.
	blank := reviewScreen("Reason", "review:mem_1:reason")
	blank.Note = "ok"
	bm, bout := testModel(t, blank)
	press(bm, "enter")
	bm.Update(tea.KeyPressMsg{Code: tea.KeyBackspace})
	bm.Update(tea.KeyPressMsg{Code: tea.KeyBackspace})
	if bm.note != "" {
		t.Fatalf("backspace did not clear reason: %q", bm.note)
	}
	if !strings.Contains(ansi.Strip(bm.View().Content), "Optional reason (leave blank for default)") {
		t.Fatalf("missing Reason placeholder when blank:\n%s", ansi.Strip(bm.View().Content))
	}
	a = sentAction(t, bm, bout, press(bm, "enter"))
	if a.Action != "note" || a.Value != "" {
		t.Fatalf("blank reason Enter did not emit empty note action: %+v", a)
	}

	// Direct answer "edit" and note outside editor fail closed.
	badAnswer, _ := testModel(t, reviewScreen("Reason", "review:mem_1:reason"))
	badAnswer.send("answer", "edit")
	if badAnswer.err != errProtocol {
		t.Fatal("Reason allowed answer=edit")
	}
	badNote, _ := testModel(t, reviewScreen("Memory", "review:mem_1:decision"))
	badNote.editing = true
	badNote.send("note", "nope")
	if badNote.err != errProtocol {
		t.Fatal("Memory allowed note action")
	}
}

func TestMemoryReviewCanRedoRules(t *testing.T) {
	for _, subject := range []string{"Memory", "Reason"} {
		s := reviewScreen(subject, "review:mem_1:"+strings.ToLower(subject))
		s.CanRedo = true
		m, out := testModel(t, s)
		if m.canRedo() {
			t.Fatalf("canRedo() must be false on %s", subject)
		}
		if strings.Contains(ansi.Strip(m.footer), "r redo") {
			t.Fatalf("footer showed redo on %s", subject)
		}
		if cmd := press(m, "r"); cmd != nil || m.waiting || out.Len() != 0 {
			t.Fatalf("r emitted redo on %s", subject)
		}
	}
	m, out := testModel(t, reviewScreen("Summary", "review:summary"))
	if !m.canRedo() {
		t.Fatal("canRedo() must be true on Summary with CanRedo=true")
	}
	if a := sentAction(t, m, out, press(m, "r")); a.Action != "redo" {
		t.Fatalf("expected redo action on Summary, got %+v", a)
	}
}

func TestMemoryReviewResizeAndNoColorFit(t *testing.T) {
	screens := []screen{
		reviewScreen("Memory", "review:mem_1:decision"),
		reviewScreen("Reason", "review:mem_1:reason"),
		reviewScreen("Summary", "review:summary"),
	}
	for _, s := range screens {
		for _, mode := range []string{"default", "editing", "pager"} {
			if mode == "editing" && s.Subject != "Reason" {
				continue
			}
			for _, noColor := range []bool{false, true} {
				for _, bg := range []color.Color{color.Black, color.White} {
					for _, size := range [][2]int{{140, 45}, {80, 30}, {40, 35}, {20, 10}, {100, 9}, {1, 1}} {
						m, _ := testModel(t, s)
						m.styles.noColor = noColor
						m.Update(tea.BackgroundColorMsg{Color: bg})
						if mode == "editing" {
							press(m, "enter")
						} else if mode == "pager" {
							press(m, "p")
						}
						m.Update(tea.WindowSizeMsg{Width: size[0], Height: size[1]})
						assertFits(t, m, size[0], size[1])
						view := m.View().Content
						if noColor {
							check := view
							if mode == "editing" {
								// huh.Input keeps textinput's reverse-video virtual cursor even with NO_COLOR.
								check = strings.Replace(check, "\x1b[7m \x1b[m", " ", 1)
							}
							if strings.Contains(check, "\x1b") {
								t.Fatalf("NO_COLOR view contains ANSI on %s/%s at %v: %q", s.Subject, mode, size, check)
							}
						}
					}
				}
			}
		}
	}
}
