package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"reflect"
	"sort"
	"strings"
	"testing"
)

type testDocument struct {
	Path    string   `json:"path"`
	Package string   `json:"package"`
	Symbols []string `json:"symbols"`
	Calls   []string `json:"calls"`
	Imports []string `json:"imports"`
	Terms   []string `json:"terms"`
}

func runDocuments(t *testing.T, input string) []testDocument {
	t.Helper()
	var output bytes.Buffer
	if err := process(strings.NewReader(input), &output); err != nil {
		t.Fatal(err)
	}
	var docs []testDocument
	for _, line := range strings.Split(strings.TrimSpace(output.String()), "\n") {
		if line == "" {
			continue
		}
		var doc testDocument
		if err := json.Unmarshal([]byte(line), &doc); err != nil {
			t.Fatalf("invalid output %q: %v", line, err)
		}
		for name, items := range map[string][]string{"symbols": doc.Symbols, "calls": doc.Calls, "imports": doc.Imports, "terms": doc.Terms} {
			if items == nil {
				t.Errorf("%s is null or missing", name)
			}
			if len(items) > 512 || !sort.StringsAreSorted(items) {
				t.Errorf("%s not sorted or exceeds bound: %d", name, len(items))
			}
			for i := 1; i < len(items); i++ {
				if items[i] == items[i-1] {
					t.Errorf("duplicate %s item %q", name, items[i])
				}
			}
		}
		docs = append(docs, doc)
	}
	return docs
}

func requestLine(path, source string) string {
	b, _ := json.Marshal(map[string]string{"path": path, "source": source})
	return string(b) + "\n"
}

func containsString(items []string, target string) bool {
	for _, item := range items {
		if item == target {
			return true
		}
	}
	return false
}

func TestExtractionAndOrderedNDJSON(t *testing.T) {
	source := `package sample
import "fmt"
// Widget provides useful documentation.
type Widget struct{}
func (w *Widget) Render() { fmt.Println("LiteralOnlyToken"); helper(); helper() }
func helper() {}
`
	docs := runDocuments(t, requestLine("a/b.go", source)+"\n"+requestLine(`a\empty.go`, "package empty"))
	if len(docs) != 2 {
		t.Fatalf("got %d documents, want 2", len(docs))
	}
	first := docs[0]
	if first.Path != "a/b.go" || first.Package != "sample" || docs[1].Path != `a\empty.go` || docs[1].Package != "empty" {
		t.Fatalf("wrong ordering or metadata: %+v", docs)
	}
	if !reflect.DeepEqual(first.Symbols, []string{"Render", "Widget", "helper"}) {
		t.Errorf("symbols = %v", first.Symbols)
	}
	if !reflect.DeepEqual(first.Calls, []string{"fmt.Println", "helper"}) {
		t.Errorf("calls = %v", first.Calls)
	}
	if !reflect.DeepEqual(first.Imports, []string{"fmt"}) {
		t.Errorf("imports = %v", first.Imports)
	}
	for _, term := range []string{"Widget", "Render", "documentation", "useful", "w"} {
		if !containsString(first.Terms, term) {
			t.Errorf("missing term %q in %v", term, first.Terms)
		}
	}
	if containsString(first.Terms, "LiteralOnlyToken") {
		t.Error("string literal was indexed")
	}
	if len(docs[1].Symbols)+len(docs[1].Calls)+len(docs[1].Imports) != 0 {
		t.Errorf("unexpected declarations in empty package: %+v", docs[1])
	}
}

func TestMalformedSourceRecovery(t *testing.T) {
	docs := runDocuments(t, requestLine("broken.go", "package recoverable\nfunc Good() { helper() }\nfunc Broken(\n"))
	if len(docs) != 1 || docs[0].Package != "recoverable" || !containsString(docs[0].Symbols, "Good") || !containsString(docs[0].Calls, "helper") {
		t.Fatalf("valid AST portions were lost: %+v", docs)
	}
}

func TestInvalidRequests(t *testing.T) {
	for _, input := range []string{
		"not json\n",
		"null\n",
		"[]\n",
		"{\"path\":\"x.go\",\"source\":42}\n",
		"{\"path\":42,\"source\":\"package p\"}\n",
		requestLine("x.txt", "package p\nfunc Hidden() {}"),
		requestLine("", "package p"),
	} {
		t.Run(strings.TrimSpace(input), func(t *testing.T) {
			docs := runDocuments(t, input)
			if len(docs) != 1 {
				t.Fatalf("got %d documents, want one", len(docs))
			}
			doc := docs[0]
			if doc.Package != "" || len(doc.Symbols)+len(doc.Calls)+len(doc.Imports)+len(doc.Terms) != 0 {
				t.Errorf("invalid input yielded populated document: %+v", doc)
			}
		})
	}
	docs := runDocuments(t, requestLine("x.txt", "package p"))
	if docs[0].Path != "x.txt" {
		t.Errorf("decoded path not preserved: %q", docs[0].Path)
	}
}

func TestBoundedAndDeterministicLists(t *testing.T) {
	var source strings.Builder
	source.WriteString("package bounded\n")
	for i := 0; i < 700; i++ {
		fmt.Fprintf(&source, "func Function%03d() { Call%03d() }\n", i, i)
	}
	input := requestLine("bounded.go", source.String())
	first := runDocuments(t, input)
	second := runDocuments(t, input)
	if len(first) != 1 || len(first[0].Symbols) != 512 || len(first[0].Calls) != 512 || len(first[0].Terms) != 512 {
		t.Fatalf("unexpected bounded lengths: %+v", first)
	}
	if !reflect.DeepEqual(first, second) {
		t.Error("repeated requests returned different lists")
	}
}
