//===----------------------------------------------------------------------===//
//
// Lexer, recursive-descent parser, and renderer for tessera rewrite rules.
//
// Grammar:
//
//   rule  ::= [ 'if' cond ',' ] expr '->' { [ var '=' ] call ';' } expr
//   cond  ::= conj { '||' conj }
//   conj  ::= unary { '&&' unary }
//   unary ::= '!' unary | '(' cond ')' | pred
//   pred  ::= ident '(' [ expr { ',' expr } ] ')'
//           | expr relop expr | call
//   relop ::= '==' | '!=' | '<' | '<=' | '>' | '>='
//   expr  ::= term { ('+' | '-') term }
//   term  ::= factor { ('*' | '/' | '%') factor }
//   factor ::= '-' factor | primary
//   primary ::= call | var | int | float | string | global | builtin
//             | '(' expr ')'
//   builtin ::= 'log2' '(' expr ')'
//   call  ::= ident '.' ident '(' [ expr { ',' expr } ] ')'
//   var   ::= ident
//   string ::= "'" { any character but "'" } "'"
//   global ::= '@' symbol
//
// The left-hand side must be a call (checked by parse-optimization-rules). A
// named predicate like `SPD(m)` takes only variables it binds (checked where
// the predicate is proven or tested); a comparison like `lib.f(n) == 1` can
// call with any expression.
//
// A variable bound by `var '='` names the call's return value, and can't
// reuse a name already bound (checked by parse-optimization-rules).
//
// A call passes the C function's arguments, in order. One the function only
// writes (val=out) must be a variable, which names where the result goes.
//
// log2 is only allowed on the right-hand side. A condition compares a string
// (by its text) or a global (by its address) only with '==' or '!='. Strings
// use single quotes so a rule can sit inside a C string without escaping.
// Arithmetic (C precedence), including negation, is allowed on the right-hand
// side and in comparisons. In a condition, '(' starts arithmetic rather than a
// nested condition when an arithmetic or comparison operator follows its ')'.
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/Diagnostics.h"
#include "src/enzyme_ad/jax/Passes/Tessera/RuleAST.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"
#include <limits>

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::enzyme::tessera;

namespace {

template <class... Ts> struct overloaded : Ts... {
  using Ts::operator()...;
};

template <class... Ts> overloaded(Ts...) -> overloaded<Ts...>;

bool isAlpha(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool isDigit(char c) { return c >= '0' && c <= '9'; }

bool isAlphaNum(char c) { return isAlpha(c) || isDigit(c); }

// The comparison a token is, if any.
std::optional<CmpOp> tokenToCmpOp(TokenType type) {
  switch (type) {
  case TokenType::EqEq:
    return CmpOp::Eq;
  case TokenType::BangEq:
    return CmpOp::Ne;
  case TokenType::Less:
    return CmpOp::Lt;
  case TokenType::LessEq:
    return CmpOp::Le;
  case TokenType::Greater:
    return CmpOp::Gt;
  case TokenType::GreaterEq:
    return CmpOp::Ge;
  default:
    return std::nullopt;
  }
}

} // namespace

namespace mlir {
namespace enzyme {
namespace tessera {

llvm::StringRef getCmpOpSpelling(CmpOp op) {
  switch (op) {
  case CmpOp::Eq:
    return "==";
  case CmpOp::Ne:
    return "!=";
  case CmpOp::Lt:
    return "<";
  case CmpOp::Le:
    return "<=";
  case CmpOp::Gt:
    return ">";
  case CmpOp::Ge:
    return ">=";
  }
  return "<invalid>";
}

//===----------------------------------------------------------------------===//
// Lexer
//===----------------------------------------------------------------------===//

Token Lexer::nextToken() {
  // Skip whitespace before testing for the end, or trailing spaces mislex.
  while (peek() == ' ' || peek() == '\n' || peek() == '\t')
    advance();

  if (peek() == '\0')
    return Token{TokenType::End, ""};

  // A qualified C++ name like `mfem::Geometry::CUBE` is one identifier (see
  // substituteRuleNames).
  auto qualifies = [&] {
    return peek() == ':' && peekNext() == ':' && pos + 2 < input.size() &&
           (isAlpha(input[pos + 2]) || input[pos + 2] == '_');
  };
  if (isAlpha(peek()) || peek() == '_' || qualifies()) {
    std::string s;
    do {
      if (qualifies()) {
        s += advance();
        s += advance();
      }
      while (isAlphaNum(peek()) || peek() == '_')
        s += advance();
    } while (qualifies());
    return Token{TokenType::Ident, s};
  }

  // '-' or '.' starts a number only when a digit follows.
  if (isDigit(peek()) ||
      ((peek() == '-' || peek() == '.') && isDigit(peekNext()))) {
    std::string num;
    if (peek() == '-') {
      num += advance();
    }
    while (isDigit(peek())) {
      num += advance();
    }
    bool isFloat = false;
    if (peek() == '.') {
      isFloat = true;
      num += advance();
      while (isDigit(peek())) {
        num += advance();
      }
    }
    // An exponent, as in 1e-12, only when digits follow.
    if ((peek() == 'e' || peek() == 'E') &&
        (isDigit(peekNext()) ||
         ((peekNext() == '-' || peekNext() == '+') && pos + 2 < input.size() &&
          isDigit(input[pos + 2])))) {
      isFloat = true;
      num += advance();
      if (peek() == '-' || peek() == '+')
        num += advance();
      while (isDigit(peek())) {
        num += advance();
      }
    }
    return Token{isFloat ? TokenType::Float : TokenType::Integer, num};
  }

  if (peek() == '(') {
    advance();
    return Token{TokenType::LParen, ""};
  }

  if (peek() == ')') {
    advance();
    return Token{TokenType::RParen, ""};
  }

  if (peek() == '.') {
    advance();
    return Token{TokenType::Dot, ""};
  }

  if (peek() == ',') {
    advance();
    return Token{TokenType::Comma, ""};
  }

  if (peek() == ';') {
    advance();
    return Token{TokenType::Semicolon, ""};
  }

  // A global's symbol, `@name`. A bare '@' is an error token.
  if (peek() == '@') {
    advance();
    std::string s;
    while (isAlphaNum(peek()) || peek() == '_' || peek() == '$' ||
           peek() == '.')
      s += advance();
    if (s.empty())
      return Token{TokenType::Error, "@"};
    return Token{TokenType::Global, s};
  }

  // No escapes. An unclosed string is an error token holding the quote.
  if (peek() == '\'') {
    size_t start = pos;
    advance();
    std::string s;
    while (peek() != '\'') {
      if (peek() == '\0') {
        pos = start + 1;
        return Token{TokenType::Error, "'"};
      }
      s += advance();
    }
    advance();
    return Token{TokenType::String, s};
  }

  if (peek() == '-' && peekNext() == '>') {
    advance();
    advance();
    return Token{TokenType::Arrow, ""};
  }

  // A '-' before a digit was lexed as a sign above; parseExpr handles `p -1`.
  switch (peek()) {
  case '+':
    advance();
    return Token{TokenType::Plus, ""};
  case '-':
    advance();
    return Token{TokenType::Minus, ""};
  case '*':
    advance();
    return Token{TokenType::Star, ""};
  case '/':
    advance();
    return Token{TokenType::Slash, ""};
  case '%':
    advance();
    return Token{TokenType::Percent, ""};
  default:
    break;
  }

  // Two-character forms first, so '!' doesn't swallow '!='.
  if (peek() == '!') {
    advance();
    if (peek() == '=') {
      advance();
      return Token{TokenType::BangEq, ""};
    }
    return Token{TokenType::Bang, ""};
  }

  if (peek() == '<') {
    advance();
    if (peek() == '=') {
      advance();
      return Token{TokenType::LessEq, ""};
    }
    return Token{TokenType::Less, ""};
  }

  if (peek() == '>') {
    advance();
    if (peek() == '=') {
      advance();
      return Token{TokenType::GreaterEq, ""};
    }
    return Token{TokenType::Greater, ""};
  }

  if (peek() == '=') {
    advance();
    if (peek() == '=') {
      advance();
      return Token{TokenType::EqEq, ""};
    }
    return Token{TokenType::Equal, "="};
  }

  // '&' and '|' are only valid doubled.

  if (peek() == '&' && peekNext() == '&') {
    advance();
    advance();
    return Token{TokenType::AndAnd, ""};
  }

  if (peek() == '|' && peekNext() == '|') {
    advance();
    advance();
    return Token{TokenType::OrOr, ""};
  }

  return Token{TokenType::Error, std::string(1, peek())};
}

//===----------------------------------------------------------------------===//
// Parser
//===----------------------------------------------------------------------===//

InFlightDiagnostic Parser::error() {
  // Later errors are fallout from the first, so they're dropped.
  if (failed)
    return InFlightDiagnostic();
  failed = true;
  InFlightDiagnostic diagnostic = emitWarning(loc);
  diagnostic << "optimization rule ignored: ";
  return diagnostic;
}

void Parser::advance() {
  current = lexer.nextToken();
  if (current.type == TokenType::Error) {
    if (current.value == "'")
      error() << "unterminated string in optimization rule";
    else
      error() << "unrecognized character '" << current.value
              << "' in optimization rule";
  }
}

Token Parser::peekAhead() {
  // Lex from a copy, not through advance(), so lookahead never reports an
  // error.
  Lexer saved = lexer;
  Token token = lexer.nextToken();
  lexer = saved;
  return token;
}

std::optional<Call> Parser::parseCall(std::string dialect_name) {
  if (current.type != TokenType::Dot) {
    error() << "expected '.' in optimization rule, got '" << current.value
            << "'";
    return std::nullopt;
  }
  advance();
  if (current.type != TokenType::Ident) {
    error() << "expected identifier in optimization rule, got '"
            << current.value << "'";
    return std::nullopt;
  }
  std::string op_name = current.value;
  advance();
  if (current.type != TokenType::LParen) {
    error() << "expected '(' in optimization rule, got '" << current.value
            << "'";
    return std::nullopt;
  }
  std::vector<Expr> args;
  advance();
  if (current.type != TokenType::RParen) {
    while (true) {
      auto expr = parseExpr();
      if (!expr)
        return std::nullopt;
      args.push_back(std::move(*expr));
      if (current.type == TokenType::RParen)
        break;
      if (current.type != TokenType::Comma) {
        error() << "expected ',' or ')' in call to '" << dialect_name << "."
                << op_name << "', got '" << current.value << "'";
        return std::nullopt;
      }
      advance();
    }
  }
  advance(); // consume ')'
  return Call{dialect_name, op_name, std::move(args)};
}

namespace {

// A number lexed with its sign, as the lexer lexes `-1`.
bool isSignedNumber(const Token &token) {
  return (token.type == TokenType::Integer || token.type == TokenType::Float) &&
         !token.value.empty() && token.value[0] == '-';
}

Expr makeArith(ArithOp op, Expr lhs, Expr rhs) {
  return Expr(Arith{op, std::make_shared<const Expr>(std::move(lhs)),
                    std::make_shared<const Expr>(std::move(rhs))});
}

} // namespace

std::optional<Expr> Parser::parseExpr() {
  auto lhs = parseTerm();
  if (!lhs)
    return std::nullopt;
  while (true) {
    ArithOp op;
    if (current.type == TokenType::Plus) {
      op = ArithOp::Add;
      advance();
    } else if (current.type == TokenType::Minus) {
      op = ArithOp::Sub;
      advance();
    } else if (isSignedNumber(current)) {
      // `p -1`: the sign is the operator, and the number is what follows it.
      op = ArithOp::Sub;
      current.value.erase(0, 1);
    } else {
      return lhs;
    }
    auto rhs = parseTerm();
    if (!rhs)
      return std::nullopt;
    lhs = makeArith(op, std::move(*lhs), std::move(*rhs));
  }
}

std::optional<Expr> Parser::parseTerm() {
  auto lhs = parseFactor();
  if (!lhs)
    return std::nullopt;
  while (true) {
    ArithOp op;
    if (current.type == TokenType::Star)
      op = ArithOp::Mul;
    else if (current.type == TokenType::Slash)
      op = ArithOp::Div;
    else if (current.type == TokenType::Percent)
      op = ArithOp::Rem;
    else
      return lhs;
    advance();
    auto rhs = parseFactor();
    if (!rhs)
      return std::nullopt;
    lhs = makeArith(op, std::move(*lhs), std::move(*rhs));
  }
}

std::optional<Expr> Parser::parseFactor() {
  if (current.type != TokenType::Minus)
    return parsePrimary();
  advance(); // consume '-'
  auto operand = parseFactor();
  if (!operand)
    return std::nullopt;
  // A negated literal is a literal, so `f(- 1)` matches like `f(-1)`. The
  // most negative integer has no positive counterpart, so it stays a Neg.
  if (auto *n = std::get_if<IntLit>(&operand->data))
    if (n->value != std::numeric_limits<int64_t>::min())
      return Expr(IntLit{-n->value});
  if (auto *n = std::get_if<FloatLit>(&operand->data))
    return Expr(FloatLit{-n->value});
  return Expr(Neg{std::make_shared<const Expr>(std::move(*operand))});
}

bool Parser::parenOpensExpr() {
  // Scan ahead on a copy of the lexer, as in peekAhead.
  Lexer scan = lexer;
  int depth = 1;
  while (depth > 0) {
    Token token = scan.nextToken();
    if (token.type == TokenType::End || token.type == TokenType::Error)
      return false;
    if (token.type == TokenType::LParen)
      ++depth;
    else if (token.type == TokenType::RParen)
      --depth;
  }
  Token next = scan.nextToken();
  switch (next.type) {
  case TokenType::Plus:
  case TokenType::Minus:
  case TokenType::Star:
  case TokenType::Slash:
  case TokenType::Percent:
    return true;
  default:
    return isSignedNumber(next) || tokenToCmpOp(next.type).has_value();
  }
}

std::optional<Expr> Parser::parsePrimary() {
  if (current.type == TokenType::LParen) {
    advance();
    auto inner = parseExpr();
    if (!inner)
      return std::nullopt;
    if (current.type != TokenType::RParen) {
      error() << "expected ')' in optimization rule expression, got '"
              << current.value << "'";
      return std::nullopt;
    }
    advance();
    return inner;
  }
  if (current.type == TokenType::Ident) {
    std::string s = current.value;
    advance();
    if (current.type == TokenType::Dot) {
      auto call = parseCall(s);
      if (!call)
        return std::nullopt;
      return Expr(std::move(*call));
    }
    // An unqualified call is a built-in. The only one is log2, e.g. to turn
    // a divisor into a shift count; the condition must ensure a power of two.
    if (current.type == TokenType::LParen) {
      if (!allowBuiltins) {
        error() << "'" << s
                << "(...)' can only be used on the right-hand side of an "
                   "optimization rule";
        return std::nullopt;
      }
      if (s != "log2") {
        error() << "unknown function '" << s
                << "' in optimization rule: a library call is written "
                   "'dialect.op(...)', and the only built-in function is log2";
        return std::nullopt;
      }
      advance(); // consume '('
      auto arg = parseExpr();
      if (!arg)
        return std::nullopt;
      if (current.type != TokenType::RParen) {
        error() << "log2 takes one argument, got '" << current.value << "'";
        return std::nullopt;
      }
      advance(); // consume ')'
      std::vector<Expr> args;
      args.push_back(std::move(*arg));
      return Expr(Call{"", s, std::move(args)});
    }
    return Var{s};
  }
  if (current.type == TokenType::Integer) {
    int64_t n;
    if (StringRef(current.value).getAsInteger(10, n)) {
      error() << "integer literal out of range: " << current.value;
      return std::nullopt;
    }
    advance();
    return Expr(IntLit{n});
  }
  if (current.type == TokenType::Float) {
    double n;
    if (StringRef(current.value).getAsDouble(n)) {
      error() << "invalid floating point literal: " << current.value;
      return std::nullopt;
    }
    advance();
    return Expr(FloatLit{n});
  }
  if (current.type == TokenType::String) {
    std::string s = current.value;
    advance();
    return Expr(StrLit{std::move(s)});
  }
  if (current.type == TokenType::Global) {
    std::string s = current.value;
    advance();
    return Expr(GlobalRef{std::move(s)});
  }
  error() << "invalid optimization rule expression";
  return std::nullopt;
}

std::optional<Cond> Parser::parseCond() {
  auto lhs = parseConj();
  if (!lhs)
    return std::nullopt;
  while (current.type == TokenType::OrOr) {
    advance();
    auto rhs = parseConj();
    if (!rhs)
      return std::nullopt;
    lhs = Cond(OrCond{box(std::move(*lhs)), box(std::move(*rhs))});
  }
  return lhs;
}

std::optional<Cond> Parser::parseConj() {
  auto lhs = parseUnary();
  if (!lhs)
    return std::nullopt;
  while (current.type == TokenType::AndAnd) {
    advance();
    auto rhs = parseUnary();
    if (!rhs)
      return std::nullopt;
    lhs = Cond(AndCond{box(std::move(*lhs)), box(std::move(*rhs))});
  }
  return lhs;
}

std::optional<Cond> Parser::parseUnary() {
  if (current.type == TokenType::Bang) {
    advance();
    auto operand = parseUnary();
    if (!operand)
      return std::nullopt;
    return Cond(NotCond{box(std::move(*operand))});
  }

  if (current.type == TokenType::LParen && !parenOpensExpr()) {
    advance();
    auto inner = parseCond();
    if (!inner)
      return std::nullopt;
    if (current.type != TokenType::RParen) {
      error() << "expected ')' in optimization rule condition, got '"
              << current.value << "'";
      return std::nullopt;
    }
    advance();
    return inner;
  }

  // An identifier followed by '(' is a predicate; anything else (including
  // `eigen.inv(x)`) starts a comparison.
  if (current.type == TokenType::Ident &&
      peekAhead().type == TokenType::LParen) {
    std::string name = current.value;
    advance(); // consume the predicate name
    advance(); // consume '('
    std::vector<Expr> args;
    if (current.type != TokenType::RParen) {
      while (true) {
        auto expr = parseExpr();
        if (!expr)
          return std::nullopt;
        if (containsArith(*expr)) {
          error() << "arithmetic cannot be used in an argument of predicate '"
                  << name << "'";
          return std::nullopt;
        }
        args.push_back(std::move(*expr));
        if (current.type == TokenType::RParen)
          break;
        if (current.type != TokenType::Comma) {
          error() << "expected ',' or ')' in predicate '" << name << "', got '"
                  << current.value << "'";
          return std::nullopt;
        }
        advance();
      }
    }
    advance(); // consume ')'
    return Cond(Pred{name, std::move(args)});
  }

  auto lhs = parseExpr();
  if (!lhs)
    return std::nullopt;
  std::optional<CmpOp> op = tokenToCmpOp(current.type);
  if (!op) {
    // A call alone is true when it returns nonzero, as in C.
    auto *call = std::get_if<Call>(&lhs->data);
    if (call && !call->isBuiltin())
      return Cond(Compare{CmpOp::Ne, std::move(*lhs), Expr(IntLit{0})});
    error() << "expected a comparison operator in optimization rule condition";
    return std::nullopt;
  }
  advance();
  auto rhs = parseExpr();
  if (!rhs)
    return std::nullopt;
  // Text and addresses are equal or not, but have no order.
  if ((isAddressLiteral(*lhs) || isAddressLiteral(*rhs)) && *op != CmpOp::Eq &&
      *op != CmpOp::Ne) {
    error() << "a string or global can only be compared with '==' or '!=', "
               "not '"
            << getCmpOpSpelling(*op) << "'";
    return std::nullopt;
  }
  return Cond(Compare{*op, std::move(*lhs), std::move(*rhs)});
}

std::optional<Rule> Parser::parseRule() {
  // 'if' is a keyword only as the first token.
  std::optional<Cond> cond;
  if (current.type == TokenType::Ident && current.value == "if") {
    advance();
    auto parsed = parseCond();
    if (!parsed)
      return std::nullopt;
    if (current.type != TokenType::Comma) {
      error() << "expected ',' after the condition of an optimization rule, "
                 "got '"
              << current.value << "'";
      return std::nullopt;
    }
    advance();
    cond = std::move(*parsed);
  }

  auto lhs = parseExpr();
  if (!lhs)
    return std::nullopt;
  if (containsArith(*lhs)) {
    error() << "arithmetic can only be used on the right-hand side or in a "
               "condition of an optimization rule, not in what it matches";
    return std::nullopt;
  }
  if (current.type != TokenType::Arrow) {
    error() << "expected '->' in optimization rule, got '" << current.value
            << "'";
    return std::nullopt;
  }
  advance();
  allowBuiltins = true;
  std::vector<Expr> rhs;
  std::vector<std::string> names;
  while (true) {
    std::string name;
    if (current.type == TokenType::Ident &&
        peekAhead().type == TokenType::Equal) {
      name = current.value;
      advance(); // consume the name
      advance(); // consume '='
    }
    auto expr = parseExpr();
    if (!expr)
      return std::nullopt;
    rhs.push_back(std::move(*expr));
    names.push_back(name);
    if (current.type != TokenType::Semicolon) {
      if (!name.empty()) {
        error() << "'" << name
                << "' is bound by the last expression of an optimization "
                   "rule, so nothing can use it";
        return std::nullopt;
      }
      break;
    }
    // Only the last expression's value is used, so earlier ones must be calls.
    auto *call = std::get_if<Call>(&rhs.back().data);
    if (!call || call->isBuiltin()) {
      error() << "'" << renderExpr(rhs.back())
              << "' is followed by ';' in an optimization rule, but only a "
                 "call can be";
      return std::nullopt;
    }
    advance();
  }
  if (current.type != TokenType::End) {
    error() << "unexpected text after the end of an optimization rule";
    return std::nullopt;
  }
  return Rule{std::move(cond), std::move(*lhs), std::move(rhs),
              std::move(names)};
}

//===----------------------------------------------------------------------===//
// Rendering
//===----------------------------------------------------------------------===//

namespace {

// Binding strength, for parenthesizing. Higher binds tighter.
enum : unsigned { PrecOr = 1, PrecAnd = 2, PrecNot = 3, PrecAtom = 4 };

unsigned precedenceOf(const Cond &cond) {
  if (std::holds_alternative<OrCond>(cond.data))
    return PrecOr;
  if (std::holds_alternative<AndCond>(cond.data))
    return PrecAnd;
  if (std::holds_alternative<NotCond>(cond.data))
    return PrecNot;
  return PrecAtom;
}

// Render `cond`, in parentheses if it binds more loosely than its context.
std::string renderCondAt(const Cond &cond, unsigned parentPrec);

std::string renderNested(const Cond &cond, unsigned parentPrec) {
  std::string inner = renderCondAt(cond, parentPrec);
  return precedenceOf(cond) < parentPrec ? "(" + inner + ")" : inner;
}

std::string renderCondAt(const Cond &cond, unsigned parentPrec) {
  return std::visit(overloaded{
                        [](const Pred &p) {
                          std::string out = p.name + "(";
                          for (size_t i = 0; i < p.args.size(); ++i) {
                            if (i)
                              out += ", ";
                            out += renderExpr(p.args[i]);
                          }
                          return out + ")";
                        },
                        [](const Compare &c) {
                          return renderExpr(c.lhs) + " " +
                                 std::string(getCmpOpSpelling(c.op)) + " " +
                                 renderExpr(c.rhs);
                        },
                        [](const NotCond &c) {
                          return "!" + renderNested(*c.operand, PrecNot);
                        },
                        [](const AndCond &c) {
                          return renderNested(*c.lhs, PrecAnd) + " && " +
                                 renderNested(*c.rhs, PrecAnd);
                        },
                        [](const OrCond &c) {
                          return renderNested(*c.lhs, PrecOr) + " || " +
                                 renderNested(*c.rhs, PrecOr);
                        },
                    },
                    cond.data);
}

} // namespace

namespace {

// '*', '/' and '%' bind tighter than '+' and '-'.
unsigned precedenceOf(ArithOp op) {
  return op == ArithOp::Add || op == ArithOp::Sub ? 1 : 2;
}

// Render an operand of `parent`, in parentheses if it binds more loosely, or
// equally on the right (`a - (b - c)`).
std::string renderArithOperand(const Expr &operand, ArithOp parent,
                               bool isRight) {
  std::string text = renderExpr(operand);
  auto *arith = std::get_if<Arith>(&operand.data);
  if (!arith)
    return text;
  unsigned own = precedenceOf(arith->op), outer = precedenceOf(parent);
  return own < outer || (isRight && own == outer) ? "(" + text + ")" : text;
}

} // namespace

llvm::StringRef getArithOpSpelling(ArithOp op) {
  switch (op) {
  case ArithOp::Add:
    return "+";
  case ArithOp::Sub:
    return "-";
  case ArithOp::Mul:
    return "*";
  case ArithOp::Div:
    return "/";
  case ArithOp::Rem:
    return "%";
  }
  return "<invalid>";
}

bool containsArith(const Expr &expr) {
  if (std::holds_alternative<Arith>(expr.data) ||
      std::holds_alternative<Neg>(expr.data))
    return true;
  if (auto *call = std::get_if<Call>(&expr.data))
    return llvm::any_of(call->args, containsArith);
  return false;
}

bool isAddressLiteral(const Expr &expr) {
  return std::holds_alternative<StrLit>(expr.data) ||
         std::holds_alternative<GlobalRef>(expr.data);
}

bool isLiteralOnly(const Expr &expr) {
  if (std::holds_alternative<IntLit>(expr.data) ||
      std::holds_alternative<FloatLit>(expr.data))
    return true;
  if (auto *arith = std::get_if<Arith>(&expr.data))
    return isLiteralOnly(*arith->lhs) && isLiteralOnly(*arith->rhs);
  if (auto *neg = std::get_if<Neg>(&expr.data))
    return isLiteralOnly(*neg->operand);
  return false;
}

std::string renderExpr(const Expr &expr) {
  return std::visit(overloaded{
                        [](const Var &v) { return v.name; },
                        [](const IntLit &n) { return std::to_string(n.value); },
                        [](const StrLit &s) { return "'" + s.value + "'"; },
                        [](const GlobalRef &g) { return "@" + g.symbol; },
                        [](const FloatLit &n) {
                          // %.17g round-trips a double exactly.
                          llvm::SmallString<32> buffer;
                          llvm::raw_svector_ostream os(buffer);
                          os << llvm::format("%.17g", n.value);
                          // Keep a '.', so it doesn't parse back as an int.
                          std::string out(buffer);
                          if (out.find_first_of(".eEn") == std::string::npos)
                            out += ".0";
                          else if (out.find('.') == std::string::npos) {
                            size_t exponent = out.find_first_of("eE");
                            if (exponent != std::string::npos)
                              out.insert(exponent, ".0");
                          }
                          return out;
                        },
                        [](const Call &c) {
                          std::string out =
                              (c.isBuiltin() ? "" : c.dialect + ".") +
                              c.opname + "(";
                          for (size_t i = 0; i < c.args.size(); ++i) {
                            if (i)
                              out += ", ";
                            out += renderExpr(c.args[i]);
                          }
                          return out + ")";
                        },
                        [](const Arith &a) {
                          return renderArithOperand(*a.lhs, a.op, false) + " " +
                                 std::string(getArithOpSpelling(a.op)) + " " +
                                 renderArithOperand(*a.rhs, a.op, true);
                        },
                        [](const Neg &n) {
                          // Negation binds tighter than any binary operator.
                          std::string text = renderExpr(*n.operand);
                          if (std::holds_alternative<Arith>(n.operand->data))
                            return "-(" + text + ")";
                          return "-" + text;
                        },
                    },
                    expr.data);
}

std::string renderCond(const Cond &cond) { return renderCondAt(cond, PrecOr); }

std::optional<Cond> parseConditionText(llvm::StringRef text, Location loc) {
  Parser parser(text.str(), loc);
  auto cond = parser.parseCond();
  if (!cond)
    return std::nullopt;
  if (parser.current.type != TokenType::End) {
    parser.error() << "unexpected trailing text in condition '" << text << "'";
    return std::nullopt;
  }
  return cond;
}

void collectVars(const Expr &expr, llvm::StringSet<> &vars) {
  if (auto *var = std::get_if<Var>(&expr.data))
    vars.insert(var->name);
  if (auto *call = std::get_if<Call>(&expr.data))
    for (const Expr &arg : call->args)
      collectVars(arg, vars);
  if (auto *arith = std::get_if<Arith>(&expr.data)) {
    collectVars(*arith->lhs, vars);
    collectVars(*arith->rhs, vars);
  }
  if (auto *neg = std::get_if<Neg>(&expr.data))
    collectVars(*neg->operand, vars);
}

void collectVars(const Cond &cond, llvm::StringSet<> &vars) {
  std::visit(overloaded{
                 [&](const Pred &p) {
                   for (const Expr &arg : p.args)
                     collectVars(arg, vars);
                 },
                 [&](const Compare &c) {
                   collectVars(c.lhs, vars);
                   collectVars(c.rhs, vars);
                 },
                 [&](const NotCond &n) { collectVars(*n.operand, vars); },
                 [&](const AndCond &a) {
                   collectVars(*a.lhs, vars);
                   collectVars(*a.rhs, vars);
                 },
                 [&](const OrCond &o) {
                   collectVars(*o.lhs, vars);
                   collectVars(*o.rhs, vars);
                 },
             },
             cond.data);
}

std::string substituteRuleNames(llvm::StringRef text,
                                const llvm::StringMap<std::string> &values,
                                Location loc) {
  if (values.empty())
    return text.str();

  // A rule that doesn't parse is left for parse-optimization-rules to report.
  std::optional<Rule> rule;
  {
    ScopedDiagnosticHandler quiet(loc.getContext(),
                                  [](Diagnostic &) { return success(); });
    Parser parser(text.str(), loc);
    rule = parser.parseRule();
  }
  if (!rule)
    return text.str();
  llvm::StringSet<> bound;
  collectVars(rule->lhs, bound);
  for (const std::string &name : rule->names)
    if (!name.empty())
      bound.insert(name);

  // Edit the text in place, not re-render it, to keep the rule's spelling.
  struct Spanned {
    Token token;
    size_t end;
  };
  SmallVector<Spanned> tokens;
  Lexer lexer{text.str()};
  for (Token token = lexer.nextToken(); token.type != TokenType::End;
       token = lexer.nextToken()) {
    if (token.type == TokenType::Error)
      return text.str();
    tokens.push_back({token, lexer.pos});
  }

  std::string out;
  size_t copied = 0;
  for (size_t i = 0, e = tokens.size(); i != e; ++i) {
    const Token &token = tokens[i].token;
    if (token.type != TokenType::Ident || bound.contains(token.value))
      continue;
    // Names in `petsc.ksp_set_type(...)` or `SPD(A)` aren't variables.
    bool partOfCall =
        (i > 0 && tokens[i - 1].token.type == TokenType::Dot) ||
        (i + 1 < e && (tokens[i + 1].token.type == TokenType::Dot ||
                       tokens[i + 1].token.type == TokenType::LParen));
    auto value = values.find(token.value);
    if (partOfCall || value == values.end())
      continue;
    size_t begin = tokens[i].end - token.value.size();
    out += text.slice(copied, begin);
    out += value->second;
    copied = tokens[i].end;
  }
  out += text.drop_front(copied);
  return out;
}

IntegerAttr getIntegerAttrForLiteral(OpBuilder &builder, int64_t value) {
  if (value >= std::numeric_limits<int32_t>::min() &&
      value <= std::numeric_limits<int32_t>::max())
    return builder.getI32IntegerAttr(static_cast<int32_t>(value));
  return builder.getI64IntegerAttr(value);
}

} // namespace tessera
} // namespace enzyme
} // namespace mlir
