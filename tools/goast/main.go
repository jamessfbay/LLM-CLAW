// goast extracts search metadata from Go source supplied as NDJSON on stdin.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"os"
	"sort"
	"strconv"
	"strings"
	"unicode"
)

const maxItems = 512
const maxLineBytes = 8 * 1024 * 1024

type request struct {
	Path   string `json:"path"`
	Source string `json:"source"`
}

type document struct {
	Path    string   `json:"path"`
	Package string   `json:"package"`
	Symbols []string `json:"symbols"`
	Calls   []string `json:"calls"`
	Imports []string `json:"imports"`
	Terms   []string `json:"terms"`
}

type names map[string]struct{}

func (n names) add(s string) {
	if s != "" && s != "_" {
		n[s] = struct{}{}
	}
}

func (n names) list() []string {
	result := make([]string, 0, len(n))
	for s := range n {
		result = append(result, s)
	}
	sort.Strings(result)
	if len(result) > maxItems {
		result = result[:maxItems]
	}
	return result
}

func emptyDocument(path string) document {
	return document{Path: path, Symbols: []string{}, Calls: []string{}, Imports: []string{}, Terms: []string{}}
}

func extract(r request) document {
	d := emptyDocument(r.Path)
	if !strings.HasSuffix(r.Path, ".go") || strings.ContainsRune(r.Path, '\x00') || strings.TrimSpace(r.Path) != r.Path {
		return d
	}
	// A non-nil source argument ensures parser never reads the named file.
	f, _ := parser.ParseFile(token.NewFileSet(), r.Path, r.Source, parser.ParseComments|parser.AllErrors|parser.SkipObjectResolution)
	if f == nil {
		return d
	}
	if f.Name != nil && f.Name.Name != "_" {
		d.Package = f.Name.Name
	}
	symbols, calls, imports, terms := names{}, names{}, names{}, names{}
	packages := names{}
	for _, spec := range f.Imports {
		if spec.Path == nil {
			continue
		}
		path, err := strconv.Unquote(spec.Path.Value)
		if err != nil {
			continue
		}
		imports.add(path)
		alias := path[strings.LastIndex(path, "/")+1:]
		if spec.Name != nil {
			alias = spec.Name.Name
		}
		packages.add(alias)
	}
	ast.Inspect(f, func(node ast.Node) bool {
		switch n := node.(type) {
		case *ast.Ident:
			terms.add(n.Name)
		case *ast.FuncDecl:
			if n.Name != nil {
				symbols.add(n.Name.Name)
			}
		case *ast.TypeSpec:
			if n.Name != nil {
				symbols.add(n.Name.Name)
			}
		case *ast.CallExpr:
			fun := n.Fun
			// Unwrap parenthesized and generic callees.
			for {
				switch x := fun.(type) {
				case *ast.ParenExpr:
					fun = x.X
				case *ast.IndexExpr:
					fun = x.X
				case *ast.IndexListExpr:
					fun = x.X
				default:
					goto unwrapped
				}
			}
		unwrapped:
			switch x := fun.(type) {
			case *ast.Ident:
				calls.add(x.Name)
			case *ast.SelectorExpr:
				if x.Sel != nil {
					name := x.Sel.Name
					if base, ok := x.X.(*ast.Ident); ok {
						if _, imported := packages[base.Name]; imported {
							name = base.Name + "." + name
						}
					}
					calls.add(name)
				}
			}
		}
		return true
	})
	for _, group := range f.Comments {
		for _, comment := range group.List {
			for _, word := range strings.FieldsFunc(comment.Text, func(r rune) bool {
				return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '_'
			}) {
				if token.IsIdentifier(word) {
					terms.add(word)
				}
			}
		}
	}
	d.Symbols, d.Calls, d.Imports, d.Terms = symbols.list(), calls.list(), imports.list(), terms.list()
	return d
}

func process(input io.Reader, output io.Writer) error {
	scanner := bufio.NewScanner(input)
	scanner.Buffer(make([]byte, 64*1024), maxLineBytes)
	encoder := json.NewEncoder(output)
	for scanner.Scan() {
		line := scanner.Bytes()
		if len(strings.TrimSpace(string(line))) == 0 {
			continue
		}
		var r request
		d := emptyDocument("")
		// Require both fields to be JSON strings; null and missing fields are invalid.
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(line, &fields); err == nil && fields != nil {
			pathErr := json.Unmarshal(fields["path"], &r.Path)
			if pathErr == nil {
				d.Path = r.Path
			}
			sourceErr := json.Unmarshal(fields["source"], &r.Source)
			if pathErr == nil && sourceErr == nil && len(fields["path"]) > 0 && fields["path"][0] == '"' && len(fields["source"]) > 0 && fields["source"][0] == '"' {
				d = extract(r)
			}
		}
		if err := encoder.Encode(d); err != nil {
			return err
		}
	}
	return scanner.Err()
}

func main() {
	if err := process(os.Stdin, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
