package paramserver

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/rpc"
	"strings"
)

// Code classifies an error so callers can react to it (brief section 5.2:
// errors MUST be distinguishable).
type Code string

const (
	CodeInvalidArgument  Code = "INVALID_ARGUMENT"  // caller's fault: never retry
	CodeNotOwner         Code = "NOT_OWNER"         // stale ownership map: refresh and retry
	CodeUnavailable      Code = "UNAVAILABLE"       // server unreachable or connection lost
	CodeTimeout          Code = "TIMEOUT"           // Wait gave up; the task may still complete
	CodeDependencyFailed Code = "DEPENDENCY_FAILED" // a dependency failed, so this task never ran
	CodeCancelled        Code = "CANCELLED"         // the caller cancelled its context
	CodeKeyCacheMiss     Code = "KEY_CACHE_MISS"    // Part D: resend the push with its full key list
	CodeUnknown          Code = "UNKNOWN"
)

var knownCodes = []Code{CodeInvalidArgument, CodeNotOwner, CodeUnavailable, CodeTimeout, CodeDependencyFailed, CodeKeyCacheMiss}

// Error is the typed error returned by tasks. Its text is "CODE: message", the
// same format the server sends, so it survives a trip through net/rpc, which
// transmits server errors as plain strings.
type Error struct {
	Code Code
	Msg  string
	Err  error // underlying cause, if any
}

func (e *Error) Error() string { return string(e.Code) + ": " + e.Msg }
func (e *Error) Unwrap() error { return e.Err }

func errorf(code Code, format string, args ...any) *Error {
	return &Error{Code: code, Msg: fmt.Sprintf(format, args...)}
}

// CodeOf reports the Code of any error returned by this package, including raw
// transport and context errors. It returns "" for nil.
func CodeOf(err error) Code {
	if err == nil {
		return ""
	}
	var pe *Error
	if errors.As(err, &pe) {
		return pe.Code
	}
	return classify(err).Code
}

// classify turns an error from net/rpc or the network into a typed *Error.
func classify(err error) *Error {
	if err == nil {
		return nil
	}
	var pe *Error
	if errors.As(err, &pe) {
		return pe
	}
	var se rpc.ServerError
	if errors.As(err, &se) {
		msg := string(se)
		for _, c := range knownCodes {
			if rest, ok := strings.CutPrefix(msg, string(c)+": "); ok {
				return &Error{Code: c, Msg: rest}
			}
		}
		return &Error{Code: CodeUnknown, Msg: msg}
	}
	switch {
	case errors.Is(err, context.DeadlineExceeded):
		return &Error{Code: CodeTimeout, Msg: err.Error(), Err: err}
	case errors.Is(err, context.Canceled):
		return &Error{Code: CodeCancelled, Msg: err.Error(), Err: err}
	}
	var ne net.Error
	if errors.Is(err, rpc.ErrShutdown) || errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) ||
		errors.Is(err, net.ErrClosed) || errors.As(err, &ne) {
		return &Error{Code: CodeUnavailable, Msg: err.Error(), Err: err}
	}
	return &Error{Code: CodeUnknown, Msg: err.Error(), Err: err}
}
